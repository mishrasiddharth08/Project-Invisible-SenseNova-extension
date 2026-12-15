"""Add SenseNova to Forge's native UI Preset without modifying enum members.

Forge's preset handler uses string option keys, so an additive public choices
wrapper and engine-owned options are sufficient. Core files, stock defaults,
enum membership and sibling extensions' recipe tables remain untouched.
"""
from __future__ import annotations

from copy import copy, deepcopy
from functools import wraps

PRESET_NAME = "sensenova"
TAG = "[Invisible-SenseNova]"


def _wrap_choices(arch):
    original = arch.choices
    if getattr(original, "_sn_injected", False):
        return

    @wraps(original)
    def choices(*args, **kwargs):
        result = list(original(*args, **kwargs))
        if PRESET_NAME not in result:
            result.append(PRESET_NAME)
        return result

    choices._sn_injected = True
    arch.choices = staticmethod(choices)


def _register_options(presets, opts):
    # Copy the plain-image SD template using Forge's real component classes.
    # Do NOT add an enum member: later sibling register() calls must stay safe.
    template = _preset_template(presets)
    ours = {}
    for key, info in template.items():
        if key.startswith("sd_"):
            target = PRESET_NAME + key[2:]
        elif key in ("forge_checkpoint_sd", "forge_additional_modules_sd",
                     "forge_unet_storage_dtype_sd"):
            target = key[:-2] + PRESET_NAME
        else:
            continue
        cloned = copy(info)
        cloned.default = deepcopy(info.default)
        if getattr(info, "section", (None,))[0] == "ui_sd":
            cloned.section = ("ui_sensenova", "SENSENOVA")
        if target.endswith("_sampler"):
            cloned.default = "Euler"
        elif target.endswith("_scheduler"):
            cloned.default = "Simple"
        elif target.endswith("_step"):
            cloned.default = 30
        elif target.endswith("_cfg"):
            cloned.default = 3.0
        elif target.endswith(("_width", "_height")):
            cloned.default = 1024
        if cloned.component is not None and not callable(cloned.component):
            raise TypeError(f"Unsupported Forge setting component: {target}")
        ours[target] = cloned
    required = {"forge_checkpoint_sensenova", "forge_additional_modules_sensenova",
                "forge_unet_storage_dtype_sensenova", "sensenova_t2i_step",
                "sensenova_t2i_cfg", "sensenova_t2i_width", "sensenova_t2i_height"}
    if not required.issubset(ours):
        raise RuntimeError("Forge's preset option layout changed; registration skipped")
    for key, info in ours.items():
        if key not in opts.data_labels:
            opts.add_option(key, info)


def _report(*args, **kwargs):
    try:
        from modules_forge import main_entry
        raw = main_entry.ui_forge_preset.choices
        names = [c[1] if isinstance(c, (tuple, list)) else c for c in raw]
        status = "OK" if PRESET_NAME in names else "MISSING"
        print(f"{TAG} UI Preset 'sensenova' served to browser: {status}")
    except Exception as error:
        print(f"{TAG} UI Preset verification unavailable: {error}")



def _preset_template(presets):
    """Keep the extension's option defaults on both Forge preset APIs."""
    if not hasattr(presets, "register_arch"):
        template = {}
        presets.register(template)
        return template

    from modules import shared
    values = {"forge_checkpoint_sd": "", "forge_additional_modules_sd": [],
              "forge_unet_storage_dtype_sd": "Automatic"}
    for mode in ("t2i", "t2i_hr", "i2i"):
        for field, value in dict(sampler="Euler", scheduler="Simple", step=20,
                                 cfg=7.0, width=1024, height=1024, batch_size=1).items():
            values[f"sd_{mode}_{field}"] = value
    return {key: shared.OptionInfo(value, key, section=(None, ""))
            for key, value in values.items()}


def _register_native(presets, opts, name):
    """Register a Neo 2.34 preset without changing the built-in architecture enum."""
    from modules import script_callbacks

    def register_at_ui():
        if name in presets.PresetArch.choices():
            return

        def sampling(mode):
            return {field: opts.data[f"{name}_{mode}_{field}"]
                    for field in ("sampler", "scheduler", "step", "cfg", "width", "height", "batch_size")}

        presets.register_arch(name, dict(name=name, arch=name, t2i=sampling("t2i"),
                                         hr=sampling("t2i_hr"), i2i=sampling("i2i")))
        models = opts.data.setdefault("forge_preset_models", {}).setdefault(name, {})
        for field, prefix in (("checkpoint", "forge_checkpoint"), ("modules", "forge_additional_modules"),
                              ("dtype", "forge_unet_storage_dtype")):
            value = opts.data.get(f"{prefix}_{name}")
            if value:
                models.setdefault(field, value)

    script_callbacks.on_ui_settings(register_at_ui, name="preset-" + name)


def install() -> bool:
    """Register at script import, before Forge builds its UI. Safe to repeat."""
    try:
        from modules import shared
        from modules_forge import presets
        arch = presets.PresetArch
        arch.choices()  # Probe compatibility before touching anything.
        _register_options(presets, shared.opts)
        if not hasattr(presets, "register_arch"):
            _wrap_choices(arch)
        key = "forge_checkpoint_sensenova"
        current = getattr(shared.opts, "sd_model_checkpoint", None)
        if not shared.opts.data.get(key) and current and "sensenova" in str(current).lower():
            shared.opts.data[key] = current
            # SenseNova has no external VAE/text encoder selection.
            shared.opts.data["forge_additional_modules_sensenova"] = []
        # Store the registration marker on the host class, not this module:
        # script/module reloads must not accumulate callbacks or choice entries.
        if not getattr(arch, "_sn_report_installed", False):
            try:
                from modules import script_callbacks
                script_callbacks.on_app_started(_report)
                arch._sn_report_installed = True
            except (ImportError, AttributeError):
                pass
        print(f"{TAG} UI Preset 'sensenova' registered (no Forge core-file edits)")
        if hasattr(presets, "register_arch"):
            _register_native(presets, shared.opts, PRESET_NAME)
        return True
    except Exception as error:
        print(f"{TAG} WARNING: SenseNova UI Preset registration failed: {error}")
        return False


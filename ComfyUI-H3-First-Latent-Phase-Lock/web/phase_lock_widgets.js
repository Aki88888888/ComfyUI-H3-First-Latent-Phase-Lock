import { app } from "../../scripts/app.js";

const previousOrder = [
    "prompt", "length", "source_index", "ref_image_size", "audio_context_frames",
    "audio_mode", "lock_window", "qwen_image", "audio_context_offset_frames",
];

app.registerExtension({
    name: "MiniMaxH3.PhaseLockWidgetMigration",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3FirstLatentPhaseLock") return;
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            configure?.call(this, info);
            const values = info.widgets_values;
            // Current ComfyUI restores named values itself. Older workflows can
            // have only an array, identified by the old reference-size slot.
            if (info.widgets_values_named || !Array.isArray(values) ||
                !["match", "max"].includes(values[3])) return;
            for (const widget of this.widgets ?? []) {
                const index = previousOrder.indexOf(widget.name);
                if (index >= 0 && values[index] != null) widget.value = values[index];
            }
        };
    },
});

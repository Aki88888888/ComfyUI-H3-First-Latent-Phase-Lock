import { app } from "../../scripts/app.js";

const previousOrder = [
    "prompt", "length", "source_index", "ref_image_size", "audio_context_frames",
    "audio_mode", "lock_window", "qwen_image", "audio_context_offset_frames",
];

// These choices are disjoint. They can also recover values from a workflow
// saved after a positional load put a combo value in the wrong widget.
const choices = {
    lock_window: ["through_selected", "opening_only"],
    qwen_image: ["source_token", "source_frame"],
    ref_image_size: ["match", "max"],
    audio_mode: ["past_context", "locked_overlap"],
    audio_context_frames: ["0", "12", "18", "24", "36", "48", "72"],
};

app.registerExtension({
    name: "MiniMaxH3.PhaseLockWidgetMigration",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MiniMaxH3FirstLatentPhaseLock") return;
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            configure?.call(this, info);
            const values = Array.isArray(info.widgets_values) ? info.widgets_values : [];
            const saved = info.widgets_values_named ?? {};
            const oldOrder = choices.ref_image_size.includes(values[3]);
            for (const widget of this.widgets ?? []) {
                const index = previousOrder.indexOf(widget.name);
                if (index < 0) continue;
                let value = saved[widget.name] ?? (oldOrder ? values[index] : undefined);
                const options = choices[widget.name];
                if (options && !options.includes(value)) {
                    // Ignore numeric widgets: their values can coincide with audio options.
                    value = values.slice(3, 8).find(candidate => options.includes(candidate));
                }
                if (value != null) widget.value = value;
            }
        };
    },
});

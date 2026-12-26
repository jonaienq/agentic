// Registers designUi() for pi-extensible-workflows. Launch it with /design-ui or from any workflow script.
import { getAgentDir } from "@earendil-works/pi-coding-agent";
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { designUiFunction } from "./design-ui.ts";

let workflows: any = null;
try {
  // Import through Pi's loader so that this uses the same workflow registry as the installed package.
  workflows = await import(createRequire(join(getAgentDir(), "npm", "package.json")).resolve("pi-extensible-workflows"));
} catch {
  workflows = null;
}

/** The model stays in the role file, so changing it there changes it here too. */
function roleModel(role: string) {
  return {
    resolve({ rootModel, availableModels }: any) {
      const fallback = `${rootModel.provider}/${rootModel.model}`;
      const file = join(getAgentDir(), "agents", `${role}.md`);
      if (!existsSync(file)) return fallback;
      const head = readFileSync(file, "utf8").split(/^---$/m)[1] ?? "";
      const model = head.match(/^model:\s*(\S+)/m)?.[1];
      const thinking = head.match(/^thinking:\s*(\S+)/m)?.[1];
      if (!model || !availableModels.has(model)) return fallback;
      return thinking ? `${model}:${thinking}` : model;
    },
  };
}

export default function designUiExtension() {
  workflows?.registerWorkflowExtension({
    source: import.meta.url,
    version: "1.0.0",
    headline: "UI design workflow with enforced screenshots, reviews and critic",
    functions: { designUi: designUiFunction },
    modelAliases: { "ui-designer-model": roleModel("ui-designer"), "ui-critic-model": roleModel("ui-critic") },
  });
}

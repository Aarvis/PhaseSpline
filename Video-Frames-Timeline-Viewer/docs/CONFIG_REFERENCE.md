# Configuration reference

Current local values, read without modifying the files. Copy a config for each experiment. Replace machine-specific dataset, checkpoint, model-cache and output paths. Remove smoke-test limits only after validating a small sample. The current defaults are not necessarily those of the blog or scored policy.

Inputs are selected through paths, selection, data/dataset and modality fields. Outputs are selected through output_dir/output_root, manifest_root, shard_root and filename fields. Preserve split and normalization provenance. Horizon, stride, image size, label vocabulary and feature dimensions must match across producers and consumers.

## package.json

[Configuration](../package.json)

| Key | Current value |
| --- | --- |
| name | "frameline-local-video-viewer" |
| version | "0.1.0" |
| private | true |
| engines.node | ">=22.13.0" |
| scripts.dev | "node scripts/run-local.mjs dev" |
| scripts.build | "vinext build" |
| scripts.start | "node scripts/run-local.mjs start" |
| scripts.test | "npm run build && node --test tests/rendered-html.test.mjs" |
| scripts.lint | "eslint . --ignore-pattern dist --ignore-pattern .next" |
| scripts.db:generate | "drizzle-kit generate" |
| dependencies.drizzle-orm | "0.45.2" |
| dependencies.mp4box | "^2.4.1" |
| dependencies.next | "16.2.6" |
| dependencies.react | "19.2.6" |
| dependencies.react-dom | "19.2.6" |
| devDependencies.@cloudflare/vite-plugin | "1.37.1" |
| devDependencies.@tailwindcss/postcss | "4.2.1" |
| devDependencies.@types/node | "22.19.19" |
| devDependencies.@types/react | "19.2.14" |
| devDependencies.@types/react-dom | "19.2.3" |
| devDependencies.@vitejs/plugin-react | "6.0.2" |
| devDependencies.@vitejs/plugin-rsc | "0.5.26" |
| devDependencies.drizzle-kit | "0.31.10" |
| devDependencies.eslint | "9.39.4" |
| devDependencies.eslint-config-next | "16.2.6" |
| devDependencies.react-server-dom-webpack | "19.2.6" |
| devDependencies.tailwindcss | "4.2.1" |
| devDependencies.typescript | "5.9.3" |
| devDependencies.vinext | "0.0.50" |
| devDependencies.vite | "8.0.13" |
| devDependencies.wrangler | "4.92.0" |
| type | "module" |

# Building the CyNLMM manual

The human manual is authored in `manual/en/` and `manual/fr/`. The public export is `../Documentation/Documentation.html`, with its complete `DocData/` directory and separate `DocAI.md`. Do not edit generated files. Node.js 22+ is required only for generation.

Use the official **CyDoc library 0.2.0** from [MrMybal/CyDoc](https://github.com/MrMybal/CyDoc), not a same-name npm registry package. From a CyDoc 0.2.0 checkout, install its dependencies and run `npm run build`. Then, from this directory, prepare the archive using the actual checkout path:

```sh
npm pack /path/to/CyDoc --ignore-scripts --pack-destination vendor
npm ci --omit=optional
npm run build
npm run check
```

The archive must be named `vendor/cydoc-0.2.0.tgz`. It and `node_modules/` stay local. The lockfile records the archive integrity and generation dependencies; `verify-version.mjs` rejects another library version or repository. If recreating the archive from a different source snapshot changes its integrity, review that source and deliberately regenerate the lockfile with `npm install --omit=optional` before committing it.

English is the source language. Keep every French page, stable page ID, parent, explicit anchor and `sourceRevision` in sync. Increase the English `revision` when its meaning changes. The compiler rejects missing or outdated required translations.

Open the generated reader directly with a file URL. Exercise its navigation tree, search, section links and language selector. The reader needs no server, Node.js or network. This manual uses text, code and built-in static diagrams, so no optional media reader is enabled. No application logo is currently supplied.

Keep private verification output under `internal/`, outside the content roots. Do not copy machine-specific paths, logs or source implementations into the public manual. Distribute the complete `Documentation/` folder; exclude this authoring workspace from binary packages.

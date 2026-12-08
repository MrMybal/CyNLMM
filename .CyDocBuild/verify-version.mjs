import { readFile } from 'node:fs/promises';

const pkg = JSON.parse(await readFile(new URL('./node_modules/cydoc/package.json', import.meta.url), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0' || pkg.repository?.url !== 'git+https://github.com/MrMybal/CyDoc.git') {
  throw new Error('This manual requires the official CyDoc 0.2.0 package built from MrMybal/CyDoc.');
}
console.log(`CyDoc ${pkg.version}`);

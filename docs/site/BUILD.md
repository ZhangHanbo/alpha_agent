# Build the Rigo SDK documentation

From the Alpha Agent repository root, use Python 3.11 and an isolated environment.

```sh
uv venv --python 3.11 build/docs-venv
uv pip sync --python build/docs-venv/bin/python --require-hashes docs/site/requirements.lock
build/docs-venv/bin/python -m playwright install chromium
build/docs-venv/bin/python scripts/build_docs.py
build/docs-venv/bin/python scripts/check_documentation.py --browser
```

Open `build/docs/index.html` directly. Distribute the full folder, including `data/` and both locales.
The site requires no server, web font, CDN, accounts, model service or simulator.
The documentation workflow verifies the build and archives a short-lived CI artifact. It has no publish step.

## Inputs

- Edit the matching files in `en/` and `zh/`. Keep the same route in each language and declare the navigation titles and stability in `navigation.yml`.
- The builder runs `scripts/generate_reference.py` before staging the language trees. If `.venv/bin/python` exists it is used for host introspection. Otherwise the isolated documentation interpreter runs the generator.
- A first build downloads the official Mermaid package at the version in `mermaid.lock.json`. It verifies SHA-512 before extracting the browser script and license. To build without network access, stage that verified tarball under `build/docs-assets/` and add `--offline`. Use `--reuse-reference` only to iterate on presentation with an existing reference tree.
- To update packages, edit `requirements.in` and run the hash-generating command in the header of `requirements.lock`. The docs environment is separate from the application lock.
- `scripts/check_documentation.py` checks rendered links, fragments, route parity, maturity tags, generated schema JSON, documented code syntax and offline assets. Its explicit browser suite lives in `tests/documentation/browser.py` so the host test suite does not depend on a docs build.

## 中文构建说明

在仓库根目录执行上述命令。首次构建会下载并校验 Mermaid 浏览器资源。将已验证的归档放到 `build/docs-assets/` 后，可以用 `--offline` 离线构建。交付时复制整个 `build/docs/` 目录，直接打开 `index.html`。修改正文时保持中英文路由一致，刷新接口与工具规范后再运行浏览器检查。

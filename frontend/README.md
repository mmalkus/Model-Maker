# Model-Maker frontend

The canvas, inspector and block library: React + TypeScript + Vite, talking
to the Python backend's HTTP API (`modelmaker-api`). The same app runs in a
browser tab and in the VS Code extension's webview.

## Develop

```bash
npm ci
modelmaker-api &   # the backend, on http://127.0.0.1:8001
npm run dev        # Vite with hot reload; proxies /api to the backend
```

`MODELMAKER_API_URL` points the dev server's `/api` proxy at another
backend (for example a second checkout's on another port).

## Build

| Command | Output | Used by |
|---|---|---|
| `npm run build` | `../modelmaker/static` | `modelmaker-api`, which serves it; it ships inside the Python wheel |
| `npm run build:vscode` | `../vscode/media/webview` | The VS Code extension's canvas webview. Leaves `modelmaker/static` alone |
| `npm run lint` | | oxlint, plus `scripts/check-host.mjs` |

## Where it runs: `src/host.ts`

Everything that differs between a browser tab and a VS Code webview goes
through `host`: the API base URL and auth token, file pickers, dialogs,
downloads, saved UI state, and handing a request to the editor's chat
assistant. A webview blocks `alert`/`confirm`/`prompt` and `<a download>`
and can't use relative `/api` URLs, so `scripts/check-host.mjs` (part of
`npm run lint`) fails on those outside `host.ts`, and on API URLs built
outside `api.ts`.

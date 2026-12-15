# Console and viewers

Choose the interface closest to the failing boundary. Preserve the run ID, case ID and selected observation before switching viewers.

```bash
rigo --local ../rigo.local.json console --runs ../runs --no-browser
```

| Viewer | Inspect | Limit |
| --- | --- | --- |
| Rigo Console | Experiments preview, plugin digest, step approvals and archived bundles | Local authenticated UI. Custom hosted runs use `rigo eval`. |
| Agent Studio | Decision timeline, RSI candidates, receipts and rollback evidence | Viewing an archived candidate never activates it |
| AlphaGym Dashboard | Environment selection, camera images and native action contract | Interactive controls can advance a simulator |
| Viser | Coordinate axes, relative poses, camera frusta and point clouds | Check units and transform timestamps independently |
| Grasp Demo | Candidate IDs, scores, contacts and visibility | A high score cannot establish a successful grasp |

## Follow a failure

A missing grasp proposal belongs first in the provider demo. A frame mismatch belongs in the 3D viewer. A rejected bound call belongs in the Console and its evidence. Keep control panels disconnected from hardware while reviewing archives. These optional project viewers are provisioned separately.

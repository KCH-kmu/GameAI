# class19 archive

Archived on 2026-11-29. Scenes, scripts, ONNX models, training configurations,
training results/checkpoints, and Diagnostics are preserved in Git.
Unity caches, editor logs/settings, and ML-Agents runtime timers are excluded.

## Restore locally

This repository uses non-cone sparse checkout. Restore this project with:

    git sparse-checkout add --no-cone /GAI-class19/

Open with the Unity version recorded in ProjectSettings/ProjectVersion.txt.
Packages/manifest.json and packages-lock.json retain the original local
ML-Agents 4.1.0 dependency path. Restore/install the sibling ml-agents-4.1.0
checkout and update that path if using a different machine or directory.
Start-PushBallContact.ps1 also expects its sibling .venv training environment.
That shared dependency/environment is outside this class19 archive.

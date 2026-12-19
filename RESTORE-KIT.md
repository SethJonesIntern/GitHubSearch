# Restore the GitHubSearch research kit on Windows

For the agent setting up the laptop from the December 18, 2026 kit.
**The kit creates its own Git checkout.** Keep the download and extracted kit
outside Git. Open the restored checkout as the research workspace.

## 1. Locate the kit and choose a destination

Use Command Prompt (`cmd.exe`) for the examples. Substitute actual paths
throughout. Check for a running transfer or restore before starting another.

- **Download** — `C:\Trip\GitHubSearch.zip` (92,742,201,267 bytes).
- **Kit** — `C:\Trip\Kit`, the folder containing `restore-all.cmd`,
  `SHA256.txt`, `windows-x64` and `repositories\parts.json`.
- **Project** — `C:\src\GitHubSearch`, a new directory on local NTFS.
  Allow 160 GB free after extracting the kit, plus scratch space for Joern.

If the existing checkout contains this guide, preserve it. Choose a fresh
sibling such as `C:\src\GitHubSearch-trip` and use that name in every command.
Report both paths and any pre-existing laptop changes. Never reset, clean,
mirror over or merge files into an existing checkout. Never overwrite local
CSVs. For an earlier kit restore see [Resume](#resume).

If the kit is already extracted, skip extraction. Otherwise confirm the
download finished and the extraction directory does not exist. Run each
command separately and stop on failure.

```bat
mkdir C:\Trip\Kit
tar.exe -xf C:\Trip\GitHubSearch.zip -C C:\Trip\Kit
```

## 2. Verify and restore

Read `START-HERE.txt` and `OMISSIONS.txt` in the kit. Keep Windows security
enabled. Two working files outside the 396 retained applications were
unavailable. Treat the collected applications as untrusted source and
avoid executing their code.

```bat
cd /d C:\Trip\Kit
windows-x64\python\python.exe -B verify-transfer.py
```

Wait for a successful exit and the verified file count. If anything is
missing or changed, obtain a good copy before continuing. Keep the laptop
awake and plugged in. From the kit directory run

```bat
call restore-all.cmd C:\src\GitHubSearch
```

The script handles the following placements relative to the project root.

| Kit input | Restored location |
| --- | --- |
| `project.bundle` | Checkout of `tool-detector-development` at `15baafe` with GitHub as `origin` |
| Two top-level LFS CSVs and `historical-lfs\` | `.git\lfs\objects\` and the two current CSVs under `pipeline\artifacts\` |
| `local-data.zip` entries under `overlay/` | Strip the prefix and preserve paths, including `pipeline\artifacts\slices\`, indexes, mapping outputs, `Wrapper\repos\` and `workspace\` |
| Private exclusions, reviewer files and stash | Exclusions appended to `.git\info\exclude` before restoration, drafts under `local-only\reviewer\research\` and stash under `local-only\private\stash.bundle` |
| 96 ZIPs under `repositories\` | 1,055 application checkouts directly under `pipeline\repos\`, each with its own Git metadata |

Leave `windows-x64\`, activation scripts, archives and `first-run-backup.zip`
in the kit. Keep the kit available for future sessions. Never stage private
data, credentials or the collected repositories.

## 3. Verify the workspace

Wait for `Full project restored`. Use the following commands from a new
Command Prompt. Repeat the first two lines for each work session.

```bat
call C:\Trip\Kit\activate.cmd
cd /d C:\src\GitHubSearch
git status --short --branch
git rev-parse HEAD
git lfs ls-files
python -B C:\Trip\Kit\check-snapshots.py .
python -B -m pytest -q -p no:cacheprovider pipeline/test_tool_binding_inventory.py pipeline/test_tool_binding_strategies.py pipeline/test_tool_binding_trace.py pipeline/test_tool_decorators.py
```

Before syncing, expect a clean branch at `15baafe`, two materialized LFS
CSVs marked `*`, 396 retained revisions and 659 other HEAD commits resolved,
and 19 passing tests. Commit resolution checks Git objects, not every
working file. Report the project path, kit path, results and any omissions.
Preserve the download and kit until Seth confirms the laptop works.

The bundle predates this guide. When online, fetch `origin` and inspect
incoming changes before updating the restored branch. Keep the frozen
application checkouts at their saved revisions. Read `AGENTS.md` for the
research state. Use the bundled `python` in place of `py -3.14`. Pass
`--joern-parse "%JOERN_HOME%" --joern "%JOERN_HOME%\joern.bat"` for Joern
jobs. Live services need separate credentials.

## Resume

- If the base restore was interrupted before `local-only\base-restored.txt`
  appeared, preserve the partial directory and start in another fresh one.
- If that marker records the kit commit and only repository extraction was
  interrupted, rerun the same `restore-all.cmd` command with the same target.
  Completed parts have `.done` markers under `local-only\archive-state\`.
  If a destination collision occurs, stop and report the affected paths.
  Do not delete repositories or manufacture completion markers.
- If all 96 parts already completed, go directly to verification. Preserve
  any later laptop commits and report differences from the frozen baseline.

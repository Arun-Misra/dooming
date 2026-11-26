# PR intake automation

`workflows/pr-intake.yml` runs on `pull_request_target` for `opened`, `reopened`,
`synchronize`, `ready_for_review` and `edited` PR events (draft PRs and bot PRs
are skipped). It never checks out or runs code from the PR head.

For each PR it:

1. **Labels the PR** from the folders its diff touches:

   | Changed path | Label(s) |
   | --- | --- |
   | `training/**` | `area:training` |
   | `training/mapgen/**`, `maps/**` | `area:training` + `area:maps` / `area:maps` |
   | `training/tests/**`, `tests/**` | `area:training` + `area:tests` / `area:tests` |
   | `submission/**` | `area:submission` |
   | `env/**` | `area:env` |
   | `docs/**` | `area:docs` |
   | `notes/**` | `area:notes` |
   | `.github/**` | `area:ci` |
   | `docker/**`, `Dockerfile` | `area:docker` |
   | anything else at repo root | `area:repo` |

   Labels are created/updated automatically with `--force`, so no manual setup
   is needed.

2. **Creates (or updates) one linked issue** titled `[PR #N] <PR title>`. The
   issue body contains:

   - a link back to the PR and the base/head refs and SHAs;
   - **Change context** - concise bullets per changed file drawn from the patch;
   - **Patch note (update vs. pre-PR repo state)** - what each file was before
     the PR and what it is now (added / removed / renamed / updated in place,
     with addition/deletion counts and hunks);
   - **Credit** - `@author` (PR author), plus any `Co-authored-by:` trailers from
     the PR body;
   - the **full unified diff** in a collapsible section (if it exceeds GitHub's
     65,536-character body cap, it is split into synced issue comments instead).

3. **Posts a comment on the PR** linking to that issue, so the link works in
   both directions.

4. **Assigns the issue to the PR author.** If the author is not a repository
   collaborator (common for first-time fork contributors), assignment fails
   gracefully and a note is added to the issue; the credit line still names them.

Re-runs update the same issue and sync the generated comments, so pushing new
commits to a PR does not create duplicate issues.

## Local check

```bash
python .github/scripts/pr_intake.py --self-test
```

This exercises the diff parser, label mapping and issue-body generator without
calling GitHub.

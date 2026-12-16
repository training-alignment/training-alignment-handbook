# Project rules

## Sanitize everything that goes to GitHub (hard rule)

This repository is public. Anything committed or pushed must read as if it
came from a generic outside lab. Material from internal sources (design docs,
dashboards, chat logs, experiment write-ups) may inform a page, but only its
general mechanism may appear, restated in our own words.

Never commit or push any of the following, in code, docs, file names, JSON
results, commit messages or PR text:

- **Internal vocabulary.** Company, team, product, framework, kernel-library
  and feature names; internal codenames, model or experiment names, metric and
  eval-set names; internal jargon and abbreviations. Describe the mechanism
  instead ("an MoE layer that replicates hot experts onto idle ranks", not the
  internal project name).
- **Hardware and machine identity.** GPU or accelerator model names, SM counts,
  memory sizes, driver/CUDA/library versions tied to a machine, host names,
  node names, IPs, VPN or network interface details, cluster or fleet sizes.
  Write "one GPU type", "a second GPU type", "two nodes of eight GPUs".
  **Exemption:** the GPU model names A40 and A16 (the handbook's own test
  GPUs) may appear, in text, file names and result JSON. Host names, driver
  versions and cluster details of those machines are still not allowed.
- **Internal pointers.** Internal URLs and domains, dashboard/trial/run/job
  IDs, branch names, commit hashes and package versions from internal repos,
  environment variables and config keys of internal systems, file paths on
  internal machines.
- **Internal numbers.** Internal model sizes, checkpoint steps, loss values,
  eval scores, rollout dates, and anything else that identifies a specific
  internal run. Use synthetic or our own measured numbers.
- **People.** Names, user IDs, emails, branch prefixes of individuals.

How to apply:

1. When adapting an internal source, rewrite from the mechanism up; do not
   translate or paraphrase it sentence by sentence, and do not reuse its
   figures.
2. Before every commit and push run `python scripts/sanitize_check.py`
   (staged changes) or `python scripts/sanitize_check.py --all` (all tracked
   files). It checks generic patterns plus the local, untracked
   `.sanitize-denylist` of concrete internal terms. A hit blocks the commit;
   do not bypass it, rewrite the text.
3. Never write a concrete internal term into a tracked file, including this
   one, a denylist, a test or a commit message. Concrete terms live only in
   `.sanitize-denylist`, which is git-ignored.
4. When unsure whether a term is internal, treat it as internal and ask.

Scope: the rule applies to new commits only. Content already on GitHub before
this rule is grandfathered and is not cleaned up or rewritten; but any line
you add or change, and any file you add or rename, must pass the check, even
inside an old file.

Hooks: on a fresh clone, install the local hooks once:

    printf '#!/bin/sh\nexec python3 "$(git rev-parse --show-toplevel)/scripts/sanitize_check.py"\n' > .git/hooks/pre-commit
    chmod +x .git/hooks/pre-commit

and run `python scripts/sanitize_check.py --range origin/main..HEAD` before
every push (the pre-push hook does this where installed).

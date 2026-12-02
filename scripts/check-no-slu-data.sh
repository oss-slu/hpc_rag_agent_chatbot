#!/usr/bin/env bash
# Fail if the repo tracks anything that must stay off this public repo:
# scraped SLU documentation, snapshots, eval question sets, data dumps and
# exports, SLU email addresses, archives or secrets.
# Runs in CI on every push and PR; run it locally with:
#   bash scripts/check-no-slu-data.sh
set -euo pipefail

MAX_BYTES=$((1024 * 1024))  # uv.lock is the largest legitimate file (~350 KB)
failed=0

fail() {
  echo "::error file=$1::$2"
  failed=1
}

# Paths are compared in lower case, so EXPORT.ZIP is caught like export.zip.
#
# Never allowed, not even in tests/fixtures/: .env files (.env, .env.local, ...;
# only .env.example) and archives.
secret_or_archive='(^|/)\.env(\..*)?$|\.(zip|tar|gz|tgz|bz2|xz|7z|rar)$'
env_example='(^|/)\.env\.example$'
# Data files: the top-level data/ folder, snapshots, dumps and exports.
# Allowed only as made-up fixtures under tests/fixtures/.
data_path='^data/|(^|/)snapshots/|\.(parquet|feather|sqlite3?|db|dump|pkl|pickle|npy|npz|csv|tsv|jsonl)$'
fixture_path='^tests/fixtures/'

# A scraped page names its Libra docs URL in a "Source:" comment (converted
# pages) or a "url:" line in its front matter (raw pages). The patterns below
# are split, and these comments leave the URL out, so this script doesn't
# match itself.
scraped_page='(Source|^url):[[:space:]]*["'"'"']?https?://docs\.libra\.'"slu\.edu"

# An eval question set (#17) has both of these fields: in YAML, or in JSON with
# quoted keys, pretty-printed or all on one line. The real sets stay on the team
# OneDrive; only made-up examples under tests/fixtures/ are allowed.
eval_answer_field='(^|[^[:alnum:]_])"?expected_'"answer\"?[[:space:]]*:"
eval_facts_field='(^|[^[:alnum:]_])"?must_'"mention\"?[[:space:]]*:"

# An SLU email address, including department subdomains. (Split like above;
# no example address here, or this script would match itself.)
slu_email='[[:alnum:]._%+-]+@([[:alnum:]-]+\.)*'"slu\.edu"

while IFS= read -r -d '' file; do
  [[ -f "$file" ]] || continue
  # tr rather than ${file,,}: macOS ships bash 3.2, which has no ,, expansion.
  lower=$(printf '%s' "$file" | tr '[:upper:]' '[:lower:]')
  if [[ "$lower" =~ $secret_or_archive && ! "$lower" =~ $env_example ]]; then
    fail "$file" "secret (.env) or archive file must not be committed"
  fi
  if [[ "$lower" =~ $data_path && ! "$file" =~ $fixture_path ]]; then
    fail "$file" "data or snapshot file must not be committed (made-up fixtures go in tests/fixtures/)"
  fi
  size=$(wc -c <"$file")
  if (( size > MAX_BYTES )); then
    fail "$file" "file is $size bytes (limit $MAX_BYTES); large files are usually data"
  fi
  if grep -Iq -E "$scraped_page" "$file"; then
    fail "$file" "looks like a scraped Libra docs page"
  fi
  if [[ ! "$file" =~ $fixture_path ]] && grep -Iq -E "$eval_answer_field" "$file" \
      && grep -Iq -E "$eval_facts_field" "$file"; then
    fail "$file" "looks like an eval question set; keep it on the team OneDrive"
  fi
  if grep -Iq -E "$slu_email" "$file"; then
    fail "$file" "contains an SLU email address"
  fi
done < <(git ls-files -z)

if (( failed )); then
  echo "SLU data check failed. Remove the files above (git rm --cached <file>) and add them to .gitignore."
  exit 1
fi
echo "SLU data check passed: no docs, snapshots, eval sets, data, emails or secrets tracked."

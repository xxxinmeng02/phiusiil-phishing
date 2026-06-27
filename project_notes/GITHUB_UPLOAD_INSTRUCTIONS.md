# GitHub Upload Instructions

Suggested repository name:

```text
phiusiil-phishing-validation
```

Suggested GitHub owner:

```text
xxxinmeng02
```

## Option A: Upload through GitHub website

1. Sign in to GitHub as `xxxinmeng02`.
2. Create a new repository named `phiusiil-phishing-validation`.
3. Choose public or private according to the conference policy.
4. Upload the contents of this package folder.
5. Commit with the message:

```text
Add PhiUSIIL phishing validation submission package
```

## Option B: Upload with Git after installing GitHub CLI

Install GitHub CLI, then run:

```bash
gh auth login
git init
git branch -M main
git add .
git commit -m "Add PhiUSIIL phishing validation submission package"
gh repo create xxxinmeng02/phiusiil-phishing-validation --private --source=. --remote=origin --push
```

Use `--public` instead of `--private` only if you are certain the venue allows public artifacts before review.

## Important submission note

This package is intentionally prepared for single-blind or identified-author submission.

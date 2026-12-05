# Security policy

## Supported versions

Only the current `main` branch is supported.

## Reporting a vulnerability

Do not open a public issue. Use GitHub's private vulnerability reporting:

<https://github.com/reda-guemry/Diagnostic-des-tumeurs-/security/advisories/new>

Include the affected commit, a minimal reproduction and the impact. Do not
include patient data, credentials or tokens in the report.

## Prototype disclaimer

This project is not a medical device and has not been clinically validated.
Do not upload identifiable patient data to the API or UI. The API has no
authentication, TLS or upload-size limit by default; deploy it behind a
reverse proxy with auth and TLS before exposing it.

## Secrets

Never commit `.env`, `~/.ssh`, GitHub tokens, MLflow credentials or dataset
files that contain personal information. The repository's `.gitignore` covers
the usual local stores but is not a substitute for reviewing `git status`.

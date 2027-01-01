# Security Policy

## Supported Versions

Only the latest release of `yet-another-onnx-builder` receives security fixes.

## Reporting a Vulnerability

Please do not open a public issue. Report vulnerabilities privately through
[GitHub private vulnerability reporting](https://github.com/xadupre/yet-another-onnx-builder/security/advisories/new).
Include the affected version, a description of the issue and, if possible,
a minimal reproduction. You should receive an answer within a week.

## Untrusted Inputs

Some entry points deserialize Python objects and can execute arbitrary code:
`python -m yobx export` with pickle, joblib or PyTorch (`torch.load`) files,
and `yobx.convert` with a pickled model. Only use them with trusted files.

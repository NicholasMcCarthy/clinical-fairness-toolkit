# Security

CFT is intended for local retrospective analysis. `cft-app` binds to localhost
by default. Do not expose a model-upload instance to untrusted users: a user who
can authorize pickle/joblib loading can execute code with the process's access.

Model deserialization is blocked unless the CLI trust flag, an explicit boolean
configuration field or the app checkbox acknowledges trust. Uploaded replacement
models require fresh app acknowledgement. These checks are not a pickle sandbox.
Use prediction CSVs when executable model files are unnecessary. Only load model
files and analysis configurations from sources you trust.

Clinical data, plots, reports and prediction artifacts may contain sensitive
information. Working data/outputs are ignored by Git; this is not access control.
Use appropriate local permissions. The standard PDF exporter permits embedded
resources only. Reports escape supplied text rather than treating it as HTML.

Report suspected vulnerabilities privately through the repository's **Security →
Report a vulnerability** facility, when enabled. Do not include identifiable
clinical data or secrets in public issues. If private reporting is unavailable,
request a private contact without publishing exploit details. No response-time
commitment or clinical certification is asserted.

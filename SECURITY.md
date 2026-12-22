# Security

- This project runs fully offline on synthetic data. It makes no network
  calls, reads no credentials, and stores nothing outside files you create.
- Config files are parsed as JSON and strictly validated (unknown keys and
  out-of-range values are rejected). Do not feed it untrusted pickle/eval
  input — there is intentionally no such code path.
- If you adapt this code to real operational data, treat store-level figures
  as sensitive business data: keep them out of public repos, and review any
  data-sharing before publishing results.
- To report a vulnerability in this code, open a private security advisory on
  the repository (or contact the maintainer directly) rather than a public
  issue with exploit details.

# Security

## What to expect of this code

scallama was written by language models and has not been audited for security. Its server
has no authentication and no encryption, and listens on `127.0.0.1` unless told otherwise.
Do not put it on a network you do not trust. That much is known and is not a report.

Only the newest version gets fixes.

## Reporting a problem

Report a security problem privately, not in a public issue: use the repository's
[private report form](https://github.com/ksteverding/scallama/security/advisories/new)
("Report a vulnerability" on the Security tab). Only [Kai](https://github.com/ksteverding) sees it.

Worth a report, for example:

- a model file, a request or a media file that makes the engine read or write outside its
  own memory or files, or run code;
- the server answering from an address or path it was not told to serve;
- `scallama pull` or `install.sh` writing outside the folders they name.

Please give the version (`scallama version`), what you sent or loaded, and what happened.
A small file or request that shows it helps most.

Kai runs this project alone, so there is no promised time for an answer. A confirmed
problem is fixed in the next version and named in its release notes, with your name if you
want it there.

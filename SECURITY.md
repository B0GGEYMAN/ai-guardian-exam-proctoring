# Security

This is a student project, not a certified product. Please read the limits below before you
use it for an exam that counts.

## Reporting a problem

If the repository's **Security** tab offers "Report a vulnerability", use that. Otherwise open
an issue that only asks for a private contact, without the details. Please never attach
pictures, names or databases of real students.

## What the server protects

- The proctor token, access codes and session tokens are random and stored only as hashes.
- Pictures and sound are analysed in memory and never written to disk.
- The database file is readable only by the user who runs the server (not on Windows).
- Old records are deleted after the retention period.

Use HTTPS for anything beyond your own machine. If the proctor token may have leaked, run
`ai-guardian token` again: the old one stops working at once.

## What it cannot do

- **Detect a forged video.** The camera is on the student's computer. A virtual camera or a
  changed page can send a recording, and the server cannot tell. It notices only a picture
  that is missing or never changes.
- **Trust the browser or the desktop agent.** Both run under the student's control. Missing
  events, or a silent agent, prove nothing.
- **Open a model from a stranger safely.** A model file can run any program when it is
  loaded. Load only models that you trained yourself.
- **Decide.** Flags, and time in which a student was not seen, are reasons to ask, not proof.

<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Security

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting instead: the **Security** tab of
this repository, then **Report a vulnerability**. Include the affected version (commit), the steps to reproduce
and the impact you expect. This is a hobby project (see the disclaimer in the README): reports are handled
best-effort, with no guaranteed response time or fix. Only the latest commit on `main` is considered; fixes are
not backported.

## Using pgmbench safely

pgmbench is a benchmark tool for your own workstation. It builds and runs code, and its server controls long
benchmark runs, so treat it like a development tool, not like a service.

- **Local by default.** `pgmbench serve` listens on `127.0.0.1` only. Requests that change something (start, stop,
  refresh, shutdown) must come from the same origin: other web sites cannot drive it from your browser, and only
  IP addresses, `localhost` and this machine's own name are accepted as host names. To use another DNS name, list
  it in `PGMBENCH_ALLOWED_HOSTS`.
- **No port at all.** Where nothing may listen on a port, use `pgmbench run` / `status` / `stop` (see README).
- **Network mode** (`host = "0.0.0.0"` in `results/server.toml`, `--host`, or `PGMBENCH_HOST`) lets other devices
  *view* progress and reports. Other devices are read-only, except two rate-limited refresh buttons. There is no
  login and no encryption, so:
  - use it only on networks you trust (never on public Wi-Fi), and turn it off when you don't need it;
  - restrict the firewall rule to the port, the private profile and your local subnet, for example (Windows,
    as administrator):
    `New-NetFirewallRule -DisplayName "pgmbench 8765" -Direction Inbound -Protocol TCP -LocalPort 8765 -Profile Private -RemoteAddress LocalSubnet -Action Allow`;
  - a tunnel or port forward that makes remote clients appear as `127.0.0.1` (for example `ssh -R`) gives them
    full control: don't expose the server that way;
  - other devices can see paths, process ids and error messages in the status output.
- **Configuration is code.** `configs/*.toml` (variants, compilers, flags, plans) end up in build scripts and
  command lines. Review them like code, and only use campaign databases and configs from people you trust.

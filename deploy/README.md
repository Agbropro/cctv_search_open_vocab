# How the CCTV Chat Search service works

Run `app.py` directly while you are setting up and testing your cameras. The
[example systemd unit](cctv-chat-search.service.example) describes how Linux
can run the same program in the background later, start it at boot, and
restart it after a failure.

## Run it directly

From the repository root, use the Python interpreter in your virtual
environment. On the current development machine that is:

```bash
/home/agbropro/code/personal/venv/llm-vision/.venv/bin/python app.py
```

Python runs under your account. The app reads `config/config.yaml`, loads the
configured `credentials.env` if it exists, and opens the enabled cameras from
`cameras.json` in live mode. With the default settings, the dashboard is at
`http://127.0.0.1:7860` and captures go into `captures_vlm/` in the repo.
Keep the terminal open and press Ctrl+C to stop. See the
[project README](../README.md) for the camera and Ollama setup.

The paths under `/opt`, `/etc`, and `/var/lib` below belong to the service
example. They do not apply when you launch Python directly.

## Read the unit from top to bottom

### `[Unit]` describes the service and its dependencies

| Entry | What it means | Accepted values and examples |
| --- | --- | --- |
| `Description=CCTV Chat Search dashboard` | The human-readable name shown in commands such as `systemctl status`. | Any human-readable label, such as `CCTV Camera Search`. Omit it to leave the unit without a custom description. |
| `After=network-online.target` | Orders startup after the network readiness target when both are started. The target does not check whether individual cameras or Ollama respond. | A space-separated list of unit names, for example `network-online.target ollama.service`. You can repeat the directive or omit it if you need no explicit ordering. |
| `Wants=network-online.target` | Asks systemd to start that target too. A failure of the target does not by itself prevent the app from starting. | A space-separated list of unit names, for example `network-online.target ollama.service`. You can repeat it or omit it if the service should pull in no extra units. |

See [systemd.unit](https://www.freedesktop.org/software/systemd/man/latest/systemd.unit.html) for how ordering and dependencies work.

### `[Service]` defines how the app runs

| Entry | What it means | Accepted values and examples |
| --- | --- | --- |
| `Type=simple` | Uses the Python process as the main process and considers the unit started immediately after spawning it. Gradio can still be loading at that point. | `simple`, `exec`, `forking`, `oneshot`, `dbus`, `notify`, `notify-reload`, or `idle`. See the service-type table below. |
| `User=cctv-search` | Runs the process under this Linux account. The account must exist on the host and is separate from your dashboard login. | A Linux username or numeric UID, such as `cctv-search` or `1001`. A system service defaults to `root` when this is omitted, unless it uses `DynamicUser=yes`. |
| `Group=cctv-search` | Sets the process's primary Linux group. | A Linux group name or numeric GID, such as `cctv-search` or `1001`. If omitted, systemd uses the selected user's primary group. |
| `WorkingDirectory=/opt/cctv-chat-search` | Sets the starting directory, like doing a `cd` before the launch. Relative paths such as `config/config.yaml` resolve from here. | An absolute directory path, or `~` for the service user's home. Prefix with `-` to tolerate a missing directory, for example `-/opt/cctv-chat-search`. If omitted, it defaults to `/` for system services or the user's home for user services. |
| `EnvironmentFile=/etc/cctv-chat-search/credentials.env` | Loads variables into the process before Python starts. The service expects this file to exist. | An absolute file path or wildcard pattern. Prefix with `-` to make a file optional. Repeat the directive for several files, or assign an empty value to clear the list. |
| `Environment=PYTHONUNBUFFERED=1` | Sends Python output to the service logs promptly. | One or more `NAME=value` assignments separated by spaces. Quote a whole assignment if its value contains spaces, for example `Environment="LABEL=Lobby Cameras"`. Repeat to add variables, or use `Environment=` to clear the assignment list. Python also accepts `-u` for the effect of `PYTHONUNBUFFERED=1`. |
| `ExecStart=/opt/cctv-chat-search/.venv/bin/python app.py` | Runs the copy of `app.py` in the working directory with the specified Python interpreter. | An absolute executable path or a bare executable name from systemd's search path, followed by arguments. Example `ExecStart=/usr/bin/python3 -u app.py`. See command syntax below. |
| `Restart=on-failure` | Restarts the process after a failure such as a crash or nonzero exit. A deliberate service stop does not trigger a restart. | `no`, `on-success`, `on-failure`, `on-abnormal`, `on-watchdog`, `on-abort`, or `always`. See the restart table below. |
| `RestartSec=5` | Waits five seconds before restarting. | A nonnegative duration. A bare number is seconds. Examples include `0`, `5`, `250ms`, `1.5s`, and `1min 30s`. The default is `100ms`. |
| `TimeoutStopSec=20` | Gives the app up to 20 seconds to stop before systemd forcibly terminates it by default. | A nonnegative duration in the same format, or `infinity` to disable the timeout. If omitted, it uses the systemd manager's stop timeout. An explicit `0` also disables it. |
| `NoNewPrivileges=true` | Prevents the process and its children from gaining new privileges through mechanisms such as setuid executables. | Any boolean spelling listed below. True enables the restriction. False leaves it off unless another setting implies it. |
| `PrivateTmp=true` | Gives the service its own view of `/tmp` and `/var/tmp`. | Any boolean spelling, or `disconnected`. True uses private directories backed by the host filesystem. False leaves the normal temporary directories visible, subject to other restrictions. `disconnected` uses a separate temporary filesystem. |
| `ProtectHome=true` | Hides `/home`, `/root`, and `/run/user` from the service. The example therefore places the app and its virtual environment under `/opt`. | Any boolean spelling, `read-only`, or `tmpfs`. True hides the home paths. False skips this protection. `read-only` keeps them visible for reads. `tmpfs` covers them with empty read-only mounts, with selected paths exposable through bind mounts. |
| `ProtectSystem=strict` | Makes most of the filesystem read-only inside the service. | Any boolean spelling, `full`, or `strict`. False skips this protection. True protects `/usr`, `/boot`, and `/efi`. `full` also protects `/etc`. `strict` protects nearly the whole filesystem, with exceptions for API filesystems and explicitly writable paths. |
| `StateDirectory=cctv-chat-search` | Creates `/var/lib/cctv-chat-search` for persistent service data, assigns it to the service account, and keeps it writable under `ProtectSystem=strict`. | One or more relative directory names separated by spaces, such as `cctv-chat-search extra-data`. Nested names such as `cctv/archive` are valid. Absolute paths and `..` are invalid. An empty assignment clears the list. See directory syntax below. |

`/var/lib` is a standard Linux location for persistent application data.
`StateDirectory` prepares the folder and the app still gets its capture path
from `app.output`. This is why the example comment asks you to set that value
to `/var/lib/cctv-chat-search/captures_vlm` if you deploy the service.
Systemd can recursively adjust ownership if the existing state directory
belongs to a different user or group. An administrator who provisions and
owns the directory separately can use `ReadWritePaths=` to allow writes to
that existing path while leaving regular filesystem permissions in effect.

The lines starting with `#` are comments for the person deploying the unit.
The device access comment is a reminder to verify that the service account
can use the GPU if the detector is configured to use one.
See [systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)
and [systemd.exec](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html).

### `[Install]` defines what happens when you enable the unit

| Entry | What it means | Accepted values and examples |
| --- | --- | --- |
| `WantedBy=multi-user.target` | Enabling the installed unit arranges startup as part of a normal multi-user boot. Starting a unit runs it now. Enabling it configures future boots. | One or more unit names separated by spaces. For example, `multi-user.target` is common for a system unit, and `default.target` is common for a user unit. Repeat the directive to add units. Omit it for no enable-time dependency from this directive. |

The `.service.example` file is a reference kept in the repository. Systemd
only uses it if someone installs and starts it as a unit.

## Value details

Boolean settings accept `yes`, `true`, `on`, or `1` for true, and
`no`, `false`, `off`, or `0` for false. Time spans can combine units,
such as `1min 30s`. The local manuals (`man systemd.service` and
`man systemd.exec`) describe what your installed version supports.
See [systemd.syntax](https://www.freedesktop.org/software/systemd/man/latest/systemd.syntax.html)
and [systemd.time](https://www.freedesktop.org/software/systemd/man/latest/systemd.time.html).

### Service types

| Value | When systemd considers the start complete |
| --- | --- |
| `simple` | After spawning the process. |
| `exec` | Once the executable has successfully launched. Good for a foreground program like `app.py` if you want a missing executable or user surfaced at startup. |
| `forking` | After the original process exits and a child continues in the background. Used by older daemons that fork themselves. |
| `oneshot` | After the command finishes. Used for a task that runs and exits. |
| `dbus` | After the service acquires the D-Bus name configured by `BusName=`. |
| `notify` | After the application sends a readiness message to systemd. |
| `notify-reload` | Like `notify`, with a systemd notification protocol for reloads as well. |
| `idle` | Similar to `simple`, but delays execution until active startup jobs have been dispatched, up to about five seconds. |

### Restart rules

| Value | What triggers an automatic restart |
| --- | --- |
| `no` | Nothing. This is the default. |
| `on-success` | A clean exit. |
| `on-failure` | A nonzero exit, an unexpected signal, a timeout, or a watchdog failure. |
| `on-abnormal` | An unexpected signal, a timeout, or a watchdog failure. An ordinary nonzero exit alone does not qualify. |
| `on-watchdog` | A watchdog timeout. This requires a configured watchdog and an app that participates in it. |
| `on-abort` | An uncaught signal that systemd does not classify as a clean exit. |
| `always` | Any exit, subject to the service type and systemd restart limits. |

For `Type=oneshot`, systemd rejects `on-success` and `always`. See
[systemd.service](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html).

### Command and directory syntax

- `ExecStart=` runs one command for a long-running service like this one.
  A `oneshot` unit can use multiple `ExecStart=` commands in sequence.
  An empty assignment clears a previous command list, which is useful in an
  override. Systemd parses command arguments itself. To use shell features
  such as redirection, explicitly invoke a shell.
- Systemd accepts these executable prefixes in `ExecStart=`: `@` changes
  the program's first argument, `-` ignores a command failure, `:`
  disables environment substitution, `+` bypasses various per-command
  restrictions, `!` skips the configured user and group switch, and
  `|` invokes a shell. The `+` and `!` prefixes are mutually exclusive.
  These prefixes are unnecessary for the example's direct Python command.
- `StateDirectory=` also supports `name:alias` for a symlink on recent
  systemd versions. Since version 257, `name:alias:ro` and `name::ro`
  can make the directory read-only inside the service. A read-only state
  directory cannot hold new captures.

See [systemd command syntax](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html#Command%20lines),
[systemd execution settings](https://www.freedesktop.org/software/systemd/man/latest/systemd.exec.html),
and [Python's environment options](https://docs.python.org/3/using/cmdline.html#envvar-PYTHONUNBUFFERED).

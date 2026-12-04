# Render hosts

## nelliepc

**This is Nellie's personal PC.** Touch only what a render needs. Change no personal settings, accounts,
power plans or apps, don't keep it busy longer than the job takes, and don't restart it without the
owner's approval.

> **Open issue (2026-12-03):** the PC dropped off the network at about 20:00, during the first detached
> test movie, and was still unreachable more than 10 minutes later. The cause is unknown. Before the
> next long render, read [If it disappears](#if-it-disappears).

### What is there

| | |
|---|---|
| CPU / RAM | Ryzen 5 7600X (6 cores, 12 threads), 31 GB |
| Windows | Home, build 26300; account `janel` (admin) |
| Linux | Ubuntu 26.04.1 on **WSL version 1**, root, no password |
| Checkout | `/root/Verdigray` (inside the Linux filesystem) |
| Disk image folder | `C:\Users\janel\WSL\Ubuntu` |

It is WSL1 because CPU virtualization (SVM) is **disabled in the BIOS**, so WSL2 cannot run. Don't
convert the distro to version 2. Don't run `wsl --install` either: here it switched on the
VirtualMachinePlatform Windows feature (since disabled again, effective at the next restart).

Keep the checkout and renders in the Linux filesystem, not under `/mnt/c`, where WSL1 I/O is slow.

### Reach it

```sh
ssh nellie                                          # Windows OpenSSH; the shell is PowerShell: chain with ;
ssh nellie 'wsl -d Ubuntu -u root -- uname -a'      # one command inside Ubuntu
```

Anything with quotes, pipes or `$` goes through PowerShell and then bash. Send a script instead:

```sh
scp job.sh nellie:job.sh
ssh nellie 'wsl -d Ubuntu -u root -- bash /mnt/c/Users/janel/job.sh; Remove-Item $HOME\job.sh'
```

### Update and build

```sh
ssh nellie 'wsl -d Ubuntu -u root --cd /root/Verdigray -- git pull --ff-only'
ssh nellie 'wsl -d Ubuntu -u root --cd /root/Verdigray -- make -j12'
ssh nellie 'wsl -d Ubuntu -u root --cd /root/Verdigray -- make fetch-models fetch-hdri fetch-textures'
```

The first lines of `make` should say both Embree 4 and Open Image Denoise were found. The checkout
comes from the public GitHub repo, so only pushed commits can be pulled.

### Render a movie that outlives SSH

**`nohup` alone does not work here.** A `nohup ... &` job started over SSH stopped as soon as the
session closed (4 lines written of an expected 40). Start the job through Windows (WMI) instead, so
it is not a child of the SSH session:

```sh
ssh nellie 'Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="wsl.exe -d Ubuntu -u root -- /root/render-job.sh scenes/movie_daves_eye.ray"}'
```

`ReturnValue 0` means it started. Anything after the scene is passed to `movie.py` (use no spaces
inside an argument). Run one job at a time: they share the log.

```sh
ssh nellie 'wsl -d Ubuntu -u root -- tail -n 3 /root/render.log'   # progress; last line is "render-job: movie.py exit N"
ssh nellie 'wsl -d Ubuntu -u root -- pkill -x mray'                # stop it (movie.py quits when a frame fails); not tested
```

`/root/render-job.sh` is a copy of [`tools/render-job.sh`](../tools/render-job.sh). To reinstall it:

```sh
scp tools/render-job.sh nellie:render-job.sh
ssh nellie 'wsl -d Ubuntu -u root -- install -m 755 /mnt/c/Users/janel/render-job.sh /root/render-job.sh; Remove-Item $HOME\render-job.sh'
```

Tested so far: the job started, and a second SSH session saw it rendering (frames 1 and 2 of 24,
about 2.6 s each). It was **not** seen to finish, because the PC dropped off the network.

The PC's power plan (Balanced) sleeps after 60 minutes idle on AC. Don't change the plan. Instead,
`render-job.sh` holds a keep-awake request while the job runs (a PowerShell process calling
`SetThreadExecutionState`). Checked on 2026-12-04 with a WMI-launched job: `powercfg /requests` listed
that process under `SYSTEM` during the render and nothing after it; `/root/keep-awake.log` shows the
call's return value (0 = refused). Whether it carries a render past the 60 minutes has not been watched.
The event log for 2026-12-03 shows a restart requested through WMI at 19:50 and sleep from 21:24 to
00:04, with no crash events.

### Copy results back

Go through the Windows side, then delete the temporary copy:

```sh
ssh nellie 'wsl -d Ubuntu -u root -- cp /root/Verdigray/renders/movies/NAME.mp4 /mnt/c/Users/janel/NAME.mp4'
scp nellie:NAME.mp4 .
ssh nellie 'Remove-Item $HOME\NAME.mp4'
```

For a folder of frames use `cp -r`, `scp -r` and `Remove-Item -Recurse`.

### If it disappears

`ssh: ... No route to host` means the PC is off, asleep or off the network. Ask the owner; someone may
be using it. Once it is back, find out why before loading it again:

```sh
ssh nellie 'Get-WinEvent -FilterHashtable @{LogName="System"; Id=1,41,42,107,506,507,1074,6006,6008; StartTime=(Get-Date).AddDays(-1)} | Select-Object TimeCreated,Id,ProviderName,Message | Format-List'
```

41 or 6008 point to a crash or power loss, 1074 to someone or something shutting it down, 42/107 or
506/507 to sleep and wake.

### How it was set up (2026-12-03)

1. `dism /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart`, one restart.
2. The official `wsl.3.0.5.0.x64.msi` from github.com/microsoft/WSL (checksum and Microsoft signature checked).
3. `wsl --import Ubuntu C:\Users\janel\WSL\Ubuntu <ubuntu-26.04.1-wsl-amd64.wsl> --version 1`
   (image from releases.ubuntu.com, checksum checked; the folder has to exist first).
4. `apt-get install g++ make git curl ca-certificates unzip python3 ffmpeg imagemagick libembree-dev`
   (Embree 4.4.0).
5. Ubuntu had no Open Image Denoise package, so the official 2.5.1 Linux tarball is in `/opt`, with its
   headers linked into `/usr/local/include` and its `libOpenImageDenoise*` libraries into `/usr/local/lib`.
   GNU `tar` failed there under WSL1 (`Function not implemented`); it was unpacked with Python's `tarfile`.

## Benchmark

`scenes/daves_eye.ray` at 960x960 (`xres` 480 changed to 960), `--seed 1 --denoise`, commit `9e417b4`
on both machines, two runs each, 2026-12-03:

| Host | Threads | Wall time | CPU time | Denoise (last run) |
|---|---|---|---|---|
| nelliepc (Ryzen 5 7600X, WSL1, g++ 15.2, Embree 4.4.0) | 12 | **5.4 s, 5.4 s** | 50.6 s | 1.6 s |
| laptop (i7-10610U, Fedora, g++ 16.2, Embree 4.5.0) | 8 | **23.7 s, 25.1 s** | 145 s | 3.9 s |

nelliepc was 4.4 to 4.6 times as fast. The laptop was not completely idle (another worker's test run was
using about one core at the start), so treat the ratio as approximate. The two images match (normalised
RMSE 0.000024).

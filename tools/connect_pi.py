"""One-time Windows setup for a Raspberry Pi on the same private network."""

import ipaddress
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


OPENSSH = Path(os.environ["SystemRoot"]) / "System32" / "OpenSSH"
SSH = OPENSSH / "ssh.exe"
KEYGEN = OPENSSH / "ssh-keygen.exe"
SSH_DIR = Path.home() / ".ssh"
PRIVATE = SSH_DIR / "roadsense_pi_ed25519"
CONFIG = SSH_DIR / "roadsense_pi.conf"
ALIAS = "roadsense-pi"


def connection_config(user, address):
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,63}", user):
        raise ValueError("Enter just the username printed by whoami.")
    ip = ipaddress.IPv4Address(address)
    if not any(ip in ipaddress.ip_network(block) for block in
               ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")):
        raise ValueError("Use the Pi's private Wi-Fi IPv4 address.")
    return f"""Host {ALIAS}
    HostName {ip}
    User {user}
    HostKeyAlias {ALIAS}
    HostKeyAlgorithms ssh-ed25519
    UserKnownHostsFile ~/.ssh/roadsense_pi_known_hosts
    IdentityFile ~/.ssh/{PRIVATE.name}
    IdentitiesOnly yes
    IdentityAgent none
    ForwardAgent no
    ConnectTimeout 8
    BatchMode yes
    StrictHostKeyChecking yes
"""


def project_key():
    # The private key stays in this Windows account, outside OneDrive.
    SSH_DIR.mkdir(mode=0o700, exist_ok=True)
    if not PRIVATE.exists():
        if Path(str(PRIVATE) + ".pub").exists():
            raise ValueError("A project public key exists without its private key. No key overwritten.")
        subprocess.run([KEYGEN, "-q", "-t", "ed25519", "-f", PRIVATE,
                        "-C", "roadsense-pi", "-N", ""], check=True)
    # Derive the public key to verify it belongs to the local private key.
    pub = subprocess.check_output([KEYGEN, "-y", "-f", PRIVATE], text=True).split()
    if len(pub) < 2 or pub[0] != "ssh-ed25519" or not re.fullmatch(r"[A-Za-z0-9+/]+=*", pub[1]):
        raise ValueError("Invalid RoadSense public key.")
    return f"ssh-ed25519 {pub[1]} roadsense-pi"


def authorize_command(key):
    # Keep existing keys, even if the last line has no terminating newline.
    return (
        "set -eu; umask 077; cd; mkdir -p .ssh; chmod 700 .ssh; "
        "touch .ssh/authorized_keys; chmod 600 .ssh/authorized_keys; "
        f"k='{key}'; "
        "grep -Fqx -- \"$k\" .ssh/authorized_keys || "
        "printf '\\n%s\\n' \"$k\" >> .ssh/authorized_keys"
    )


def main():
    print("RoadSense | Pair this laptop with your Raspberry Pi")
    print("This grants this Windows account SSH access as the Pi user.")
    print("Use a trusted Wi-Fi network. Keep the Pi fingerprint visible.")
    if len(sys.argv) == 3:
        user, address = sys.argv[1:]
        print(f"Connecting to {user}@{address}")
    else:
        user = input("Pi username (whoami): ").strip()
        address = input("Pi Wi-Fi IPv4 address (hostname -I): ").strip()
    settings = connection_config(user, address)
    key = project_key()
    print("Check the SHA256 fingerprint against the Pi before typing yes.")
    print("If they differ, stop. Type the Pi password only at the SSH prompt.", flush=True)
    # OpenSSH owns the console prompt. Python never reads or saves the password.
    with tempfile.TemporaryDirectory(dir=SSH_DIR) as folder:
        candidate = Path(folder) / "config"
        candidate.write_text(settings, encoding="ascii")
        base = [SSH, "-F", candidate]
        subprocess.run([*base, "-o", "BatchMode=no", "-o", "StrictHostKeyChecking=ask",
                        ALIAS, authorize_command(key)], check=True)
        # A separate connection must work with public-key authentication alone.
        subprocess.run([*base, "-o", "PreferredAuthentications=publickey", ALIAS,
                        "whoami; hostname; uname -m; ls -1 /dev/video* 2>/dev/null || true"],
                       check=True)
        candidate.replace(CONFIG)
    print("CONNECTED - RoadSense key login verified.")
    print(f"Saved SSH settings in {CONFIG}")
    print("Tell Codex: Pi connected. You can close this window.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError, KeyboardInterrupt, subprocess.CalledProcessError) as error:
        print("\nConnection not verified. Check the message above.")
        if not isinstance(error, subprocess.CalledProcessError):
            print(error)
        print("Share the error only. Never share a password or private key.")
        sys.exit(1)

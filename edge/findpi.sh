#!/bin/bash
# Usage: ./findpi.sh PI_USER KNOWN_HOST (the address saved in ~/.ssh/known_hosts when you first connected)
# Find the Pi on the current Wi-Fi by its saved SSH key and print the addresses to use.
user=${1:?PI_USER missing}; known=${2:?KNOWN_HOST missing}
net=$(ip -4 route get 1.1.1.1 2>/dev/null | grep -oP 'src \K[0-9]+\.[0-9]+\.[0-9]+')
[ -n "$net" ] || { echo "Laptop is not on a network"; exit 1; }
for pass in 1 2 3; do  # the first pass can miss hosts that are slow to wake
  for ip in $(seq -f "$net.%g" 1 254 | xargs -P 50 -I{} timeout 2 bash -c '(exec 3<>/dev/tcp/{}/22) 2>/dev/null && echo {}'); do
    state=$(timeout 12 ssh -o BatchMode=yes -o ConnectTimeout=6 -o StrictHostKeyChecking=yes -o HostKeyAlias=$known \
      "$user@$ip" 'echo PI; systemctl --user is-active airq' 2>/dev/null)
    if [[ $state == PI* ]]; then
      echo "Pi found. Logger: $(tail -1 <<<"$state")"
      echo "Phone page:  https://$ip:8443"
      echo "Laptop:      ssh -o HostKeyAlias=$known $user@$ip"
      exit 0
    fi
  done
done
echo "Pi not found on $net.x. Check that the Pi and laptop are on the same Wi-Fi."; exit 1

# Use the app from your phone (NordVPN Meshnet)

The app keeps running on your PC. Your phone's browser opens the same page over NordVPN Meshnet, a private link
between your own devices. It is off until you turn it on.

## What it needs

1. NordVPN on the PC and on the phone, signed in to the same account, with Meshnet turned on in both.
2. The PC awake, with the app running.
3. The address starts with http, not https, so the browser may say "not secure". Meshnet encrypts the traffic between
   your devices, but only while Meshnet is on: open the address only with Meshnet on.
4. Anyone holding your unlocked phone can use the app, and the app runs programs on the PC. Keep a screen lock on.
5. Buttons that open a window on the PC (choosing a folder or file, opening Blender or Unity) still open it on the PC.
6. Boxes that take a file (a picture, a model, a hair or animation file, a pack zip) have "From the PC" next to their
   own button. It lists the PC's Desktop, Downloads, Documents and Pictures, so you can pick a file from the PC as well as
   from the phone. Only files of the kind that box takes are shown.

## Find the two addresses

1. PC: NordVPN, "Devices in Meshnet", the "This device" card. It looks like `100.64.0.10`.
2. Phone: NordVPN, "Products", "Meshnet". It shows the phone's Meshnet IP.
3. In the PC's NordVPN, open the phone's "Manage device" and keep "Remote access to your device" on. Traffic routing
   can stay off.

## Turn it on

1. In the app, open "Is everything ready?", then "Your phone (NordVPN Meshnet)", "Use the app from my phone".
2. Pick this PC's address (the list shows the Meshnet addresses the PC has now) and type the phone's. Click Save.
3. Copy the firewall command the panel shows. Open PowerShell as administrator (Start, type PowerShell, right-click,
   "Run as administrator"), paste it and press Enter. It lets only your phone reach the app's port. Do this once.
4. Click "Turn on". The status says which address to open, for example `http://100.64.0.10:8765`.
5. On the phone, with Meshnet on, open that address in Chrome or Safari. Add it to the home screen if you like.

If Windows asks whether to let Python through the firewall the first time, do not press Cancel: Cancel can make a
Block rule that wins over the rule above. If the phone cannot connect, look in Windows Defender Firewall with Advanced
Security, Inbound Rules, for a python rule with the Action "Block", and disable it.

If Meshnet is off when the app starts, or NordVPN reconnects and the address drops for a moment, the app opens the
address again within about 15 seconds.

If either address changes, save the new one, remove the old rule with `Remove-NetFirewallRule -DisplayName "VGAC phone"`
and run the new command the panel shows.

## Check it is private

From a device that is not your phone (another PC on Meshnet, or the phone with Meshnet off), the address must not open.
The app answers that address only for your phone's Meshnet address.

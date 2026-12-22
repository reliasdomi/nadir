#!/bin/sh
# X server, window manager, panel, desktop icons, VNC and the noVNC web client on :6080
chown -R user:user /home/user
su user -c 'Xvfb :1 -screen 0 1440x900x24 -nolisten tcp &' ; sleep 1
su user -c 'dbus-launch --exit-with-session openbox-session &' ; sleep 1
su user -c 'tint2 &'
su user -c 'pcmanfm --desktop &'
su user -c 'x11vnc -display :1 -forever -shared -nopw -localhost -quiet &'
exec websockify --web /usr/share/novnc 0.0.0.0:6080 localhost:5900

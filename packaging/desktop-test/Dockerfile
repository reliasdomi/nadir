# A Linux desktop in a container, reachable as a web page (noVNC), to test the app the way a person or
# a computer-use agent would: by looking at the screen and clicking. No terminal emulator is installed.
FROM debian:bookworm
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      xvfb x11vnc novnc websockify openbox tint2 pcmanfm mousepad chromium xdg-utils dbus-x11 \
      fonts-dejavu libexpat1 libgl1 libglib2.0-0 shared-mime-info adwaita-icon-theme >/dev/null \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -s /bin/sh user && mkdir -p /home/user/Downloads /home/user/Desktop /home/user/.config/openbox \
 && echo 'export CHROMIUM_FLAGS="--no-sandbox --no-first-run --disable-dev-shm-usage"' > /etc/chromium.d/nosandbox
COPY start.sh /start.sh
ENV DISPLAY=:1 APPIMAGE_EXTRACT_AND_RUN=1 BROWSER=chromium
EXPOSE 6080
CMD ["/bin/sh", "/start.sh"]

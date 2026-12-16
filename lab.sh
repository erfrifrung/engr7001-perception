#!/usr/bin/env bash
# Public bootstrap only. Never put the private archive inside this checkout.
set -e -o pipefail
umask 077
case "${1:-help}" in
 doctor)
   echo "Host: $(uname -sm)"
   missing=0
   for tool in python3 sha256sum cmake g++ colcon; do
     command -v "$tool" >/dev/null || { echo "Missing $tool"; missing=1; }
   done
   if [[ ! -r /opt/ros/jazzy/setup.bash ]]; then echo 'Missing ROS 2 Jazzy'; exit 1; fi
   source /opt/ros/jazzy/setup.bash
   for pkg in ament_cmake launch_ros rclpy std_msgs sensor_msgs visualization_msgs rosbag2_py rosbag2_storage_sqlite3 rosbag2_storage_mcap rviz2; do
     ros2 pkg prefix "$pkg" >/dev/null || missing=1
   done
   /usr/bin/python3 -B -c 'import numpy,rclpy,rosbag2_py,launch_ros,sensor_msgs.msg,visualization_msgs.msg'
   df -h "$HOME"
   echo 'GPU diagnostics are optional for passive practice.'
   command -v rocminfo >/dev/null && rocminfo | grep -E 'Name: +gfx' || true
   exit "$missing";;
 unpack)
   archive="${2:-$HOME/Downloads/WP3-Lab-Kit-20261216.zip}"
   python3 -B - "$archive" <<'PY'
from pathlib import Path
import hashlib,io,os,stat,sys,zipfile
p=Path(sys.argv[1]).expanduser()
if not p.is_file():sys.exit('Download the private ZIP first or pass its path as argument two.')
if p.stat().st_size!=1410420:sys.exit('Unexpected archive size. Download the original file again.')
data=p.read_bytes()
if hashlib.sha256(data).hexdigest()!='a5e56a588f69f2253bfee166add3b6d8df16eb96de26f5c97e814fa414897a7d':sys.exit('Archive digest mismatch. Stop.')
dest=Path.home().resolve()/'WP3-Lab-20261216'
if dest.exists() or dest.is_symlink():sys.exit('Destination already exists. Inspect it first. Nothing overwritten.')
if any((d/'.git').exists() for d in dest.parents):sys.exit('Home directory is in a Git checkout. Stop.')
with zipfile.ZipFile(io.BytesIO(data)) as z:
    idx={n:h for h,n in (l.split('  ',1) for l in z.read('MANIFEST.sha256').decode().splitlines())}
    if len(z.namelist())!=len(idx)+1 or set(z.namelist())!=set(idx)|{'MANIFEST.sha256'}:sys.exit('Invalid inventory')
    for n,h in idx.items():
        if Path(n).is_absolute() or '..' in Path(n).parts or stat.S_ISLNK(z.getinfo(n).external_attr>>16) or hashlib.sha256(z.read(n)).hexdigest()!=h:sys.exit('Invalid archive entry')
    dest.mkdir(mode=0o700)
    for info in z.infolist():
        f=Path(z.extract(info,dest))
        f.chmod(0o700 if info.external_attr>>16 & 0o111 else 0o600)
print('Verified and unpacked',len(idx),'files plus manifest. Open',dest/'START.md')
PY
   ;;
 *) echo 'bash lab.sh unpack [ZIP]   |   bash lab.sh doctor';;
esac

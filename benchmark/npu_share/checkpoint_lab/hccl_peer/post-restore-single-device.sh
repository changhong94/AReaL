set -eu
test "$(stat -c '%t:%T' /dev/davinci6)" = ed:6
test "$(stat -c '%t:%T' /dev/null)" = 1:3
case "$(stat -c '%t:%T' /dev/davinci7)" in
  1:3) ;;
  ed:7)
    awk '$5 == "/dev" && / - tmpfs / && !/ shared:| master:/ { ok=1 } END {exit !ok}' /proc/self/mountinfo
    awk '$5 == "/dev/davinci7" && !/ shared:| master:/ { ok=1 } END {exit !ok}' /proc/self/mountinfo
    mount --bind /dev/null /dev/davinci7
    ;;
  *) exit 67 ;;
esac
test "$(stat -c '%t:%T' /dev/davinci7)" = 1:3
test "$(stat -c '%t:%T' /dev/davinci6)" = ed:6

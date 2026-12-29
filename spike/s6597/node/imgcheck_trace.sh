# imgcheck_trace.sh: the content check trace6597.sh (#6596's developer's, IMGCHECK=) runs on a node as `bash -c "$(cat
# this)"`, pinned to the lease's CPUs: node/img6597.sh's check (the base's pinned digest, its layers plus one, aiter
# c2f06e016 clean and loaded from /app/aiter-test, composable_kernel f93c029e09), nothing built. Prints "IMGCHECK OK
# <full image id>" or "IMGCHECK FAIL <why>".
cpus=$(taskset -pc $$ | awk -F': ' '{print $2}')
out=$(bash /shared/amdgpu/home/xingjche_qle/agent_team/s6597/v9o/node/img6597.sh "$cpus" trace check 2>&1 | tail -1)
if [[ $out == "image "*" ok:"* ]]; then
  echo "IMGCHECK OK $(podman image inspect -f '{{.Id}}' localhost/xingjche_6597:aiter_c2f06e016)"
else
  echo "IMGCHECK FAIL $out"
fi

# What C++ changes

Python selects images, fits blocks and updates their identities. The C++ extension combines repeated operations on large pixel arrays to reduce the number of passes and temporary copies. You can also use a separate C++ receiver for ROS 2 images.

| Choice | Where to look | What changes |
|---|---|---|
| Pixel calculations | [Python dispatch](../versions/v3/wp3_live/geometry_cache.py#L621-L640) and [C++ functions](../versions/v3/cpp/wp3_cpp_core.cpp#L434-L443) | Turn depth into table points, fill a height map, group points and prepare a grey image. |
| Additional calculations | [Policy functions](../versions/v3/cpp/wp3_policy_kernels.cpp#L615-L626) and [cloud functions](../versions/v3/cpp/wp3_cloud_kernels.cpp#L781-L784) | Test many cuts at once, or combine views and pack a 3D display message. |
| Receiving images | [C++ subscriber](../versions/v3/ros2_ws/src/wp3_cpp_ingest/src/wp3_cpp_ingest_node.cpp#L101-L126) and [Python reader](../versions/v3/wp3_live/shm_ingest_client.py#L368-L437) | The subscriber writes recent images into shared memory. Python selects pairs and copies their pixels. Requires ROS 2 and Linux. |

The display can run in a separate process with either implementation. Check the settings below to see which calculations used C++.

## Build and check without a robot

On Linux, start in a virtual environment at the repository root. Use a C++17 compiler, Python development headers and `python3-config` for the active interpreter. The extension uses pybind11 to call C++ from Python.

```bash
cd versions/v3
python3 -m pip install -r requirements-test.txt
bash cpp/build_cpp_core.sh
WP3_CPP_CORE=required python3 -c 'from wp3_live.cpp_bridge import get_cpp_core; print(get_cpp_core().ABI_VERSION)'
python3 -m pytest -q -rsx tests
```

For macOS with Apple Clang, use the following in place of the Linux build line, from `versions/v3`. The Linux shared-memory producer tests still require Linux.

```bash
suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
clang++ -bundle -undefined dynamic_lookup -O3 -std=c++17 -fPIC \
  -ffp-contract=off -fno-math-errno -fno-trapping-math -pthread \
  $(python3 -m pybind11 --includes) cpp/wp3_cpp_core.cpp \
  cpp/wp3_policy_kernels.cpp cpp/wp3_cloud_kernels.cpp \
  -o "wp3_live/_wp3_cpp_core$suffix"
```

### Which implementation runs?

- [Core loader](../versions/v3/wp3_live/cpp_bridge.py#L19-L56) · `WP3_CPP_CORE=0` selects Python. The default falls back to Python if the extension cannot load. Use `required` to make a loading failure stop the run. Some inputs still require Python.
- [Policy](../versions/v3/wp3_live/cpp_policy.py#L27-L45) · `WP3_CPP_POLICY=1` requests the extra functions. Check that the loaded module supports them. [Cloud configuration](../versions/v3/docs/SPEEDUP_LEVERS_11DEC.md#L16-L22) uses `WP3_CPP_CLOUD=1`.
- [Launch options](../versions/v3/scripts/launch_live.sh#L124-L126) · `--cpp-ingest true` requests native reception. The `--tier-c` preset also changes other settings, including the requested rate and overlay. A comparison of whole presets measures all those differences together.

## What the tests compare

The [core test](../versions/v3/tests/test_tier_c_cpp_acceleration.py#L36-L80) disables the extension, saves the Python results, then requires it and repeats the scene. Colours, cell counts and masks require exact equality. Positions and heights use a numerical tolerance. Matching the number of regions leaves individual block positions and angles unchecked.

The [additional tests](../versions/v3/tests/test_speedup_levers_11dec.py#L119-L283) compare summaries of policy outputs, individual arrays and packed cloud bytes. The pytest skip list identifies comparisons that need extra software or input data. The [Ubuntu workflow](../.github/workflows/offline.yml) imports the built module and checks its interface version before running tests.

The [lab measurements](RESULTS.md#camera-timing-and-scene-timing) compare complete configurations. The [synthetic comparison](RESULTS.md#reproduce-the-synthetic-table) times a perception call using generated inputs. Neither isolates the contribution of every C++ function.

One issue remains in the shared-memory receiver. If the producer reuses a slot after Python selects an image but before it finishes copying, the copied pixels may belong to a later frame.

# ETH3D's multi-view evaluation tool (https://github.com/ETH3D/multi-view-evaluation), built in a container so that
# its dependencies (PCL, Boost, Eigen) stay off the host. Built by `gsbench evaluate` on first use.
FROM ubuntu:22.04

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libboost-filesystem-dev libboost-system-dev libeigen3-dev libpcl-dev \
 && rm -rf /var/lib/apt/lists/*

# The commit gsbench was checked with
ARG COMMIT=0daa4f4
RUN git clone https://github.com/ETH3D/multi-view-evaluation.git /src \
 && cd /src && git checkout ${COMMIT} \
 # Its Release flags still say -std=c++11, but Ubuntu 22.04's PCL 1.12 needs C++14 or later
 && sed -i 's/-std=c++11/-std=c++17/' CMakeLists.txt \
 && cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /build -j"$(nproc)" \
 && cp /build/ETH3DMultiViewEvaluation /usr/local/bin/ \
 && rm -rf /src /build

ENTRYPOINT ["ETH3DMultiViewEvaluation"]

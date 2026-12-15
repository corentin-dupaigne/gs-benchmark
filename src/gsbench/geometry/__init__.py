"""Geometry evaluation against the ETH3D laser scans.

1. depth: render a depth map of each trained model from every training camera (gsbench.geometry.depth)
2. fuse: fuse the depth maps into a surface point cloud with a TSDF (not written yet)
3. evaluate: score the point cloud with the ETH3D multi-view evaluation program (not written yet)

Results go to <output>/<method>/<scene>/geometry, next to the method's image results.
"""

from setuptools import find_packages, setup

package_name = "agro_coordinator"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ian Rosales",
    maintainer_email="ianmorais60@gmail.com",
    description="Heterogeneous multi-robot task allocator for orchard diseases (sprayers) and ground weeds (weeders).",
    license="MIT",
    entry_points={
        "console_scripts": [
            "task_allocator_node = agro_coordinator.task_allocator_node:main",
        ],
    },
)

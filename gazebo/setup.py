from glob import glob

from setuptools import setup

package_name = 'kinova_refuel_sim'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                ('share/' + package_name, ['package.xml']),
                ('share/' + package_name + '/launch', glob('launch/*.py')),
                ('share/' + package_name + '/config', glob('config/*')),
                ('share/' + package_name + '/worlds', glob('worlds/*')),
                ('share/' + package_name + '/urdf', glob('urdf/*'))],
    install_requires=['setuptools'], zip_safe=True, license='Apache-2.0',
    description='Humble / Fortress refuel sim', entry_points={'console_scripts': ['scene_gen = kinova_refuel_sim.scene_gen:main',
                                                                          'sim_gripper_action = kinova_refuel_sim.sim_gripper_action:main']})

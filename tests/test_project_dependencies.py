"""Explicit CPU training must avoid the CUDA-first dependency directory."""
import unittest
from tools.project import dependency_folders,configure_cpu_threads


class ProjectDependencyTests(unittest.TestCase):
    def test_low_memory_sets_pools_before_dependency_imports(self):
        env={'OPENBLAS_NUM_THREADS':'24','UNCHANGED':'value'}
        self.assertEqual(configure_cpu_threads([],env),{})
        self.assertEqual(env['OPENBLAS_NUM_THREADS'],'24')
        limits=configure_cpu_threads(['--low-memory'],env)
        self.assertEqual(len(limits),4)
        self.assertTrue(all(value=='1' for value in limits.values()))
        self.assertEqual(env['OPENBLAS_NUM_THREADS'],'1');self.assertEqual(env['UNCHANGED'],'value')

    def test_cpu_flag_or_environment_excludes_cuda(self):
        for args,env in ((['--device','cpu'],{}),(['--device=cpu'],{}),([] ,{'PCSX_RL_CPU_ONLY':'1'})):
            paths=dependency_folders(args,env)
            self.assertNotIn('.training_cuda_deps',paths)
            self.assertEqual(paths[0],'.training_deps')

    def test_default_and_cuda_keep_existing_preference(self):
        for args in ([],['--device','cuda'],['--device','auto']):
            self.assertEqual(dependency_folders(args,{})[0],'.training_cuda_deps')


if __name__=='__main__':unittest.main()

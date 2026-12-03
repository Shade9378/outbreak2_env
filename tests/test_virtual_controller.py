"""Virtual-target startup validation with no controller or driver access."""
import unittest
from src.environment.virtual_controller import ensure_neutral,attach_virtual_pad


class Pad:
    def __init__(self):self.primes=[];self.resets=0
    def reset(self):self.resets+=1
    def update(self):pass
    def right_joystick(self,**kwargs):self.primes.append(kwargs)


class VirtualControllerTests(unittest.TestCase):
    def test_transient_attach_failure_retries_without_device_changes(self):
        from unittest.mock import Mock
        pad=object();factory=Mock(side_effect=[AssertionError('The virtual device could not connect to ViGEmBus.'),pad])
        waits=[]
        self.assertIs(attach_virtual_pad(factory,sleep=waits.append),pad)
        self.assertEqual(factory.call_count,2);self.assertEqual(waits,[.25])

    def test_attach_failure_is_bounded_and_other_errors_are_not_retried(self):
        from unittest.mock import Mock
        factory=Mock(side_effect=AssertionError('The virtual device could not connect to ViGEmBus.'))
        waits=[]
        with self.assertRaisesRegex(RuntimeError,'after3 attempts'):attach_virtual_pad(factory,sleep=waits.append)
        self.assertEqual(factory.call_count,3);self.assertEqual(waits,[.25,.5])
        other=Mock(side_effect=AssertionError('unexpected failure'))
        with self.assertRaisesRegex(AssertionError,'unexpected'):attach_virtual_pad(other,sleep=waits.append)
        self.assertEqual(other.call_count,1)

    def test_neutral_target_has_no_priming(self):
        pad=Pad()
        self.assertEqual(ensure_neutral(pad,get_index=lambda p:2,read=lambda i:{'lx':0}),2)
        self.assertFalse(pad.primes)

    def test_stale_read_is_primed_once_without_buttons(self):
        pad=Pad();now=[0.]
        def sleep(value):now[0]+=value
        index=ensure_neutral(pad,get_index=lambda p:1,read=lambda i:{'lx':7 if not pad.primes else 0},
            clock=lambda:now[0],sleep=sleep)
        self.assertEqual(index,1)
        self.assertEqual(pad.primes,[dict(x_value=1,y_value=0)])

    def test_failed_neutral_guard_stops_bounded(self):
        pad=Pad();now=[0.]
        def sleep(value):now[0]+=value
        with self.assertRaisesRegex(RuntimeError,'verified neutral'):
            ensure_neutral(pad,timeout=.4,get_index=lambda p:0,read=lambda i:{'lx':4},clock=lambda:now[0],sleep=sleep)
        self.assertLess(now[0],.5)
        self.assertGreater(pad.resets,1)

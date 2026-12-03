"""Only the exact notebook payload survives the scripted collectible whitelist."""
import unittest
from src.environment.document_pickups import DocumentWhitelist
from tests.test_navigation_setup import Memory


class DocumentWhitelistTests(unittest.TestCase):
    def fixture(self):
        memory=Memory();addresses=[0x110000,0x1100C0,0x110180,0x110240]
        memory.values.update({0x30095A:40,0x30095C:1,0x3D1B60:addresses[0],0x3D1B58:addresses[-1]})
        writes=[]
        for index,(address,payload) in enumerate(zip(addresses,[1,2,0xFFFF,0x8000])):
            memory.values.update({address+0x28:addresses[index+1] if index+1<len(addresses) else 0,
                address+0x30:5,address+0x3C:1,address+0x40:index,address+0x50:100+index,address+0x52:payload})
        def write(address,value):writes.append((address,value));memory.values[address]=value
        return DocumentWhitelist(memory,write),memory,writes,addresses

    def test_preserves_notebook_and_plain_examine_messages(self):
        whitelist,memory,writes,addresses=self.fixture();report=whitelist.apply()
        self.assertEqual(writes,[(addresses[0]+0x3C,0),(addresses[3]+0x3C,0)])
        self.assertTrue(report['notebook_enabled'])
        self.assertEqual(memory.values[0x3D4EFC],0x12000000)
        self.assertEqual(memory.values[addresses[2]+0x3C],1)

    def test_script_reenable_is_suppressed_again(self):
        whitelist,memory,writes,addresses=self.fixture();whitelist.apply()
        memory.values[addresses[0]+0x3C]=1;whitelist.apply()
        self.assertEqual(writes[-1],(addresses[0]+0x3C,0))
        self.assertEqual(len(writes),3)

    def test_invalid_list_and_wrong_scenario_fail_without_writes(self):
        for scenario,head in [(1,0x110000),(40,3)]:
            whitelist,memory,writes,_=self.fixture();memory.values.update({0x30095A:scenario,0x3D1B60:head})
            with self.assertRaises(RuntimeError):whitelist.apply()
            self.assertEqual(writes,[])

    def test_reused_node_with_same_list_endpoints_is_not_written(self):
        whitelist,memory,writes,addresses=self.fixture();whitelist.apply();writes.clear()
        memory.values[addresses[0]+0x30]=3
        memory.values[addresses[0]+0x3C]=1
        whitelist.apply()
        self.assertEqual(writes,[])
        self.assertEqual(memory.values[addresses[0]+0x3C],1)

    def test_new_collectible_in_middle_is_found_with_same_endpoints(self):
        whitelist,memory,writes,addresses=self.fixture();whitelist.apply();writes.clear()
        new=0x110300
        memory.values.update({addresses[1]+0x28:new,new+0x28:addresses[2],new+0x30:5,
            new+0x3C:1,new+0x40:9,new+0x50:109,new+0x52:3})
        whitelist.apply()
        self.assertEqual(writes,[(new+0x3C,0)])

    def test_reused_node_during_snapshot_is_rescanned_before_any_write(self):
        whitelist,memory,writes,addresses=self.fixture();read=memory.read;changed=False
        def racing(fields):
            nonlocal changed
            if not changed and any(field.name=='0_payload' for field in fields):
                changed=True;memory.values[addresses[0]+0x30]=3
            return read(fields)
        memory.read=racing;report=whitelist.apply()
        self.assertTrue(changed);self.assertTrue(report['notebook_enabled'])
        self.assertNotIn((addresses[0]+0x3C,0),writes)

    def test_perpetually_changing_identity_fails_closed(self):
        whitelist,memory,writes,_=self.fixture();read=memory.read
        def racing(fields):
            values=read(fields)
            if '0_payload' in values:values['0_kind']=3
            return values
        memory.read=racing
        with self.assertRaisesRegex(RuntimeError,'three attempts'):whitelist.apply()
        self.assertEqual(writes,[])


if __name__=='__main__':unittest.main()

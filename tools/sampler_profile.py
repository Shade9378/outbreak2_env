"""Measure nested sampler costs without changing policy observations."""
import time


def attach(env):
    backend=env.unwrapped.backend
    counters=dict(pine_requests=0,pine_request_bytes=0,pine_response_bytes=0,pine_seconds=0.,backend_reads=0,backend_read_seconds=0.,encodes=0,encode_seconds=0.)
    request=backend.client._request;read=backend.read;encode=backend.encoder.encode
    def counted_request(payload):
        start=time.perf_counter()
        try:
            result=request(payload);counters['pine_response_bytes']+=len(result)+5;return result
        finally:
            counters['pine_requests']+=1;counters['pine_request_bytes']+=len(payload)+4;counters['pine_seconds']+=time.perf_counter()-start
    def counted_read():
        start=time.perf_counter()
        try:return read()
        finally:counters['backend_reads']+=1;counters['backend_read_seconds']+=time.perf_counter()-start
    def counted_encode(values):
        start=time.perf_counter()
        try:return encode(values)
        finally:counters['encodes']+=1;counters['encode_seconds']+=time.perf_counter()-start
    backend.client._request=counted_request;backend.read=counted_read;backend.encoder.encode=counted_encode
    return counters


def difference(current,previous):return {key:current[key]-previous[key] for key in current}

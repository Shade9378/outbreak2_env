#include <windows.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <stddef.h>

typedef struct { WORD buttons; BYTE lt, rt; SHORT lx, ly, rx, ry; } Pad;
typedef struct { DWORD packet; Pad pad; } State;
typedef struct { BYTE type, subtype; WORD flags; Pad pad; WORD left_motor, right_motor; } Caps;
typedef struct {
    volatile LONG sequence;
    DWORD magic;
    ULONGLONG heartbeat;
    State state;
    volatile DWORD consumed_packet, consumer_pid;
    DWORD version, duration, flags;
    volatile LONG timing_sequence;
    DWORD timing_packet, status;
    float start_game, end_game;
    DWORD start_ui, end_ui;
    float now_game;
    DWORD now_ui, capabilities, reserved;
} Channel;

_Static_assert(offsetof(Channel, version)==40, "Legacy channel prefix");
_Static_assert(sizeof(Channel)==96, "Python channel layout");
typedef struct { State state; DWORD duration; } BatchPhase;
typedef struct { DWORD offset, size; } BatchField;
typedef struct { float start_game,end_game; DWORD start_ui,end_ui,status,guard; DWORD values[128]; } BatchResult;
typedef struct {
    volatile LONG sequence; DWORD magic,packet,count,field_count;
    volatile LONG result_sequence; DWORD completed,reason;
    BatchPhase phases[4]; BatchField fields[128]; BatchResult results[4];
} BatchChannel;
_Static_assert(sizeof(BatchChannel)==3280, "Batch channel layout");

static Channel *channel;
static HANDLE mapping;
static SRWLOCK state_lock = SRWLOCK_INIT;
static DWORD command_packet, output_packet, previous_status;
static float start_game;
static DWORD start_ui;
static DWORD publication_misses;
static int initialized, expired, failed, gate_fault, yielded;
static uintptr_t *ee_export;
static uintptr_t validated_base;
static BatchChannel *batch;
static HANDLE batch_mapping;
static BatchPhase batch_phases[4];
static BatchField batch_fields[128];
static BatchField validated_batch_fields[128];
static DWORD validated_batch_count;
static uintptr_t validated_batch_ram;
static DWORD batch_count,batch_fields_count,batch_index,batch_events[2];
static WORD batch_room[3];
static int batch_active,batch_finished;

static DWORD batch_guard(void) {
    uintptr_t base=validated_base;
    if (*(volatile WORD *)(base+0x30095A)!=batch_room[0] || *(volatile WORD *)(base+0x30095C)!=batch_room[1] || *(volatile WORD *)(base+0x30095E)!=batch_room[2]) return 1;
    if (*(volatile BYTE *)(base+0x7B6CA4) || *(volatile BYTE *)(base+0x4DB3AE) || *(volatile BYTE *)(base+0x4C5E10)!=1 || *(volatile BYTE *)(base+0x4C5E18)!=1 || *(volatile BYTE *)(base+0x4C5E19)>6) return 1;
    if (*(volatile WORD *)(base+0x4C6350)<2000 || *(volatile BYTE *)(base+0x4DB437) || *(volatile BYTE *)(base+0x3D4EF6)) return 1;
    if (*(volatile DWORD *)(base+0x3D4EF8)!=batch_events[0] || *(volatile DWORD *)(base+0x3D4EFC)!=batch_events[1]) return 1;
    for (int i=0;i<50;i++) if (*(volatile BYTE *)(base+0x44DE90+i*0xDB0)) return 1;
    for (int i=0;i<255;i++) if (*(volatile BYTE *)(base+0x3E1C5C+i*0x3C) && *(volatile BYTE *)(base+0x3E1C60+i*0x3C)==i+1 && !*(volatile BYTE *)(base+0x3E1C84+i*0x3C)) return 1;
    return 0;
}

static int load_batch(DWORD packet) {
    if (!batch) {
        WCHAR name[160];DWORD n=GetEnvironmentVariableW(L"PCSX_RL_LOCAL_PAD",name,128);
        if (!n || n>=128) return 0;
        wcscat(name,L"_Batch");
        batch_mapping=OpenFileMappingW(FILE_MAP_ALL_ACCESS,FALSE,name);
        if (batch_mapping) batch=(BatchChannel *)MapViewOfFile(batch_mapping,FILE_MAP_ALL_ACCESS,0,0,4096);
    }
    if (!batch) return 0;
    LONG sequence=batch->sequence;MemoryBarrier();
    if ((sequence&1) || batch->magic!=0x42544348 || batch->packet!=packet || !batch->count || batch->count>4 || !batch->field_count || batch->field_count>128) return 0;
    batch_count=batch->count;batch_fields_count=batch->field_count;
    memcpy(batch_phases,batch->phases,batch_count*sizeof(BatchPhase));
    memcpy(batch_fields,batch->fields,batch_fields_count*sizeof(BatchField));
    MemoryBarrier();if (sequence!=batch->sequence) return 0;
    for (DWORD i=0;i<batch_count;i++) if (!batch_phases[i].duration || batch_phases[i].duration>120) return 0;
    if (validated_batch_ram!=validated_base || validated_batch_count!=batch_fields_count || memcmp(validated_batch_fields,batch_fields,batch_fields_count*sizeof(BatchField))) {
        for (DWORD i=0;i<batch_fields_count;i++) {
            BatchField f=batch_fields[i];MEMORY_BASIC_INFORMATION info;
            if ((f.size!=1 && f.size!=2 && f.size!=4) || f.offset>0x2000000-f.size || !VirtualQuery((void *)(validated_base+f.offset),&info,sizeof(info)) || info.State!=MEM_COMMIT || (info.Protect&(PAGE_NOACCESS|PAGE_GUARD))) return 0;
        }
        memcpy(validated_batch_fields,batch_fields,batch_fields_count*sizeof(BatchField));validated_batch_count=batch_fields_count;validated_batch_ram=validated_base;
    }
    for (int i=0;i<3;i++) batch_room[i]=*(volatile WORD *)(validated_base+0x30095A+2*i);
    batch_events[0]=*(volatile DWORD *)(validated_base+0x3D4EF8);batch_events[1]=*(volatile DWORD *)(validated_base+0x3D4EFC);
    batch_index=0;batch_finished=0;
    InterlockedIncrement(&batch->result_sequence);batch->completed=0;batch->reason=batch_guard();
    MemoryBarrier();InterlockedIncrement(&batch->result_sequence);
    if (batch->reason) batch_finished=1;
    return 1;
}

static DWORD capture_batch(float game,DWORD ui) {
    DWORD guard=batch_guard();
    InterlockedIncrement(&batch->result_sequence);
    BatchResult *result=&batch->results[batch_index];
    result->start_game=start_game;result->end_game=game;result->start_ui=start_ui;result->end_ui=ui;
    result->status=26|(publication_misses<<8);result->guard=guard;
    for (DWORD i=0;i<batch_fields_count;i++) {result->values[i]=0;memcpy(&result->values[i],(void *)(validated_base+batch_fields[i].offset),batch_fields[i].size);}
    batch->completed=batch_index+1;batch->reason=guard;
    MemoryBarrier();InterlockedIncrement(&batch->result_sequence);
    return guard;
}

static int clocks(float *game, DWORD *ui, int *paused) {
    if (!ee_export) ee_export=(uintptr_t *)GetProcAddress(GetModuleHandleW(NULL), "EEmem");
    if (!ee_export || !*ee_export) return 0;
    uintptr_t base=*ee_export;
    if (base!=validated_base) {
        const DWORD offsets[]={0x830D08,0x300974,0x7B6CA4};
        for (int i=0;i<3;i++) {
            MEMORY_BASIC_INFORMATION memory;
            if (!VirtualQuery((void *)(base+offsets[i]), &memory, sizeof(memory)) ||
                memory.State!=MEM_COMMIT || (memory.Protect&(PAGE_NOACCESS|PAGE_GUARD))) return 0;
        }
        validated_base=base;
    }
    *game=*(volatile float *)(base+0x830D08);
    *ui=*(volatile DWORD *)(base+0x300974);
    *paused=*(volatile BYTE *)(base+0x7B6CA4)==4;
    return isfinite(*game) && *game>=0;
}

static void open_channel(void) {
    WCHAR name[128];
    if (channel) return;
    DWORD size = GetEnvironmentVariableW(L"PCSX_RL_LOCAL_PAD", name, 128);
    if (!size || size >= 128 || wcsncmp(name, L"Local\\PCSX_RL_", 14)) return;
    mapping = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
    if (mapping) channel = (Channel *)MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Channel));
}

__declspec(dllexport) DWORD WINAPI XInputGetState(DWORD index, State *state) {
    if (index || !state) return ERROR_DEVICE_NOT_CONNECTED;
    memset(state, 0, sizeof(*state));
    open_channel();
    ULONGLONG publication_wait=0;
retry:
    if (channel && channel->magic == 0xC0DEC0DE) {
        AcquireSRWLockExclusive(&state_lock);
        int copied=0;
        for (int attempt=0; attempt<3; ++attempt) {
            LONG before = channel->sequence;
            if (before & 1) continue;
            MemoryBarrier();
            State copy = channel->state;
            ULONGLONG heartbeat = channel->heartbeat;
            DWORD version=channel->version, duration=channel->duration, flags=channel->flags;
            MemoryBarrier();
            if (before != channel->sequence) continue;
            copied=1;publication_wait=0;
            float game=0;DWORD ui=0;int paused=0;
            int valid=clocks(&game,&ui,&paused);
            int gate=version==3 && (flags&4);
            int timed=(version==2 || version==3) && (flags&1) && duration>0 && duration<=120;
            if (!gate) gate_fault=0;
            if (!initialized || copy.packet!=command_packet) {
                initialized=1;command_packet=copy.packet;start_game=game;start_ui=ui;
                expired=yielded=0;failed=gate_fault;output_packet++;
                batch_active=0;
                if (gate && (flags&16)) {
                    if (!valid || !load_batch(copy.packet)) failed=1;
                    else {batch_active=1;if (batch_finished) expired=1;}
                }
            }
            if (batch_active) {copy.pad=batch_phases[batch_index].state.pad;duration=batch_phases[batch_index].duration;}
            int use_ui=timed||(flags&2)||paused;
            if (timed && !expired && !failed) {
                if (!valid || game<start_game || (DWORD)(ui-start_ui)>0x10000000) failed=1;
                else if (use_ui ? (DWORD)(ui-start_ui)>=2*duration : game-start_game>=duration) expired=1;
            }
            if (batch_active && expired && !batch_finished && !failed) {
                DWORD guard=capture_batch(game,ui);
                if (!guard && batch_index+1<batch_count) {
                    batch_index++;start_game=game;start_ui=ui;expired=0;output_packet++;
                    copy.pad=batch_phases[batch_index].state.pad;duration=batch_phases[batch_index].duration;
                } else batch_finished=1;
            }
            DWORD status=(failed?4:(expired?2:(timed?1:0)))|(use_ui?8:0);
            if (GetTickCount64()-heartbeat>=500) {status=4;if (gate) gate_fault=1;}
            int wait=gate && valid && !(status&4) && (expired || !timed);
            if (gate && (flags&8) && !yielded) {wait=0;yielded=1;}
            if (wait) status|=16;
            if (status!=previous_status) {output_packet++;previous_status=status;}
            memset(state,0,sizeof(*state));
            if (!(status&6)) *state=copy;
            state->packet=output_packet;
            InterlockedIncrement(&channel->timing_sequence);
            channel->timing_packet=copy.packet;channel->status=status;
            channel->start_game=start_game;channel->start_ui=start_ui;
            if ((status&6) && !(channel->reserved&6)) {channel->end_game=game;channel->end_ui=ui;}
            channel->reserved=status|(publication_misses<<8);
            channel->now_game=game;channel->now_ui=ui;
            channel->capabilities=valid?0x54494D33:0;
            MemoryBarrier();InterlockedIncrement(&channel->timing_sequence);
            channel->consumed_packet = copy.packet;
            channel->consumer_pid = GetCurrentProcessId();
            if (wait) {
                ReleaseSRWLockExclusive(&state_lock);
                Sleep(1);
                goto retry;
            }
            break;
        }
        if (!copied) {
            publication_misses++;
            if (!publication_wait) publication_wait=GetTickCount64();
            if (GetTickCount64()-publication_wait<500) {
                ReleaseSRWLockExclusive(&state_lock);
                Sleep(1);
                goto retry;
            }
            gate_fault=failed=1;
            memset(state,0,sizeof(*state));
            InterlockedIncrement(&channel->timing_sequence);
            channel->status=4;channel->reserved=4|(publication_misses<<8);
            MemoryBarrier();InterlockedIncrement(&channel->timing_sequence);
        }
        ReleaseSRWLockExclusive(&state_lock);
    }
    return ERROR_SUCCESS;
}

__declspec(dllexport) DWORD WINAPI XInputSetState(DWORD index, void *vibration) {
    return index ? ERROR_DEVICE_NOT_CONNECTED : ERROR_SUCCESS;
}

__declspec(dllexport) DWORD WINAPI XInputGetCapabilities(DWORD index, DWORD flags, Caps *caps) {
    if (index || !caps) return ERROR_DEVICE_NOT_CONNECTED;
    memset(caps, 0, sizeof(*caps));
    caps->type=1; caps->subtype=1;
    caps->pad.buttons=0xF3FF; caps->pad.lt=255; caps->pad.rt=255;
    caps->pad.lx=caps->pad.ly=caps->pad.rx=caps->pad.ry=32767;
    return ERROR_SUCCESS;
}

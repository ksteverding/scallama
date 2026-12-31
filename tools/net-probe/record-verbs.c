// A single test thread uses one or two paths. Each send completes a posted receive
// on its own QP, using the provider operations that the Java probe calls.
#include <infiniband/verbs.h>
#include <stdlib.h>
#undef ibv_query_port
#undef ibv_reg_mr

enum { depth = 16, bad_recv_status = 1, short_recv = 2, fail_qp = 3, fail_poll = 4, fail_send = 5,
       fail_repost = 6, bad_id = 7, bad_opcode = 8, bad_send_status = 9 };

struct queue {
    struct ibv_cq cq;
    struct ibv_qp *owner;
    struct ibv_wc entries[depth];
    int count, polls;
};

struct receive {
    uint64_t id;
    struct ibv_sge sge;
};

struct connection {
    struct ibv_qp qp;
    struct queue send, recv;
    struct receive posted[depth];
    int index, count, sent;
    uint32_t psn;
};

static struct path {
    struct ibv_context context;
    struct ibv_pd pd;
    struct ibv_mr mr;
    struct connection connections[3];
    int index, port_checked, gid_checked, created;
} paths[2];

static struct ibv_device devices[] = {{.name = "mock0"}, {.name = "mock1"}};
static struct ibv_device *list[] = {devices, devices + 1, NULL};
static void *host;
static size_t size;
static int lists, mode, injected, completed;
static int peers = 1, path_count = 2;

int probe_peers(int count) {
    if (lists || host || mode || completed || (count != 1 && count != 2)) return EINVAL;
    peers = 3;
    path_count = count;
    return 0;
}

// Select a fault before a run. Zero checks the run and resets the recorder.
int probe_test(int next) {
    if (lists || host || paths[0].context.device || paths[1].context.device) return EBUSY;
    int expected = (1 << (peers * path_count)) - 1;
    if (!next && (mode ? !injected : completed != expected)) return EINVAL;
    mode = next;
    completed = injected = 0;
    peers = 1;
    path_count = 2;
    return 0;
}

int cudaHostAlloc(void **out, size_t bytes, unsigned flags) {
    size_t payload = peers == 1 ? 65536 : 1028;
    if (host || flags || bytes != peers * (depth + 2) * payload) return EINVAL;
    size = bytes;
    *out = host = calloc(1, bytes);
    return host ? 0 : ENOMEM;
}

int cudaFreeHost(void *ptr) {
    if (!host || ptr != host || paths[0].mr.pd || paths[1].mr.pd) return EINVAL;
    free(host);
    host = NULL;
    return 0;
}

struct ibv_device **ibv_get_device_list(int *count) {
    lists++;
    *count = 2;
    return list;
}

void ibv_free_device_list(struct ibv_device **value) {
    if (value == list) lists--;
}

const char *ibv_get_device_name(struct ibv_device *device) {
    return device->name;
}

// Check the offset of every stripe, including the peer and receive slot.
static int valid(struct connection *c, struct ibv_sge *sg, size_t slot) {
    struct path *p = (struct path *)c->qp.context;
    size_t bytes = size / peers / (depth + 2), stripe = bytes / path_count;
    if (!sg || !p->mr.pd || sg->lkey != p->mr.lkey || sg->length != stripe) return 0;
    size_t offset = (c->index * (depth + 2) + slot) * bytes + p->index * stripe;
    return offset + stripe <= size && sg->addr == (uintptr_t)host + offset;
}

static int post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad) {
    struct connection *c = (struct connection *)qp;
    if (!bad || !wr || wr->next || wr->num_sge != 1 || wr->wr_id > depth ||
        !valid(c, wr->sg_list, 1 + wr->wr_id) ||
        qp->state < IBV_QPS_INIT || c->count == depth) return EINVAL;
    if (mode == fail_repost && c->sent && qp->context == &paths[1].context) {
        *bad = wr;
        injected = 1;
        return EIO;
    }
    // Reposting a buffer too early must invalidate the payload under test.
    memset((void *)wr->sg_list->addr, 0xa5, wr->sg_list->length);
    c->posted[c->count++] = (struct receive){wr->wr_id, *wr->sg_list};
    return 0;
}

static int post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad) {
    struct connection *c = (struct connection *)qp;
    if (!bad || !wr || wr->next || wr->num_sge != 1 || !valid(c, wr->sg_list, 0) ||
        wr->opcode != IBV_WR_SEND || wr->send_flags != IBV_SEND_SIGNALED ||
        qp->state != IBV_QPS_RTS || !c->count ||
        c->send.count == depth || c->recv.count == depth) return EINVAL;
    if (mode == fail_send) {
        *bad = wr;
        injected = 1;
        return EIO;
    }
    struct receive r = c->posted[0];
    memmove(c->posted, c->posted + 1, --c->count * sizeof(r));
    memcpy((void *)r.sge.addr, (void *)wr->sg_list->addr, r.sge.length);
    c->send.entries[c->send.count++] = (struct ibv_wc){.wr_id = wr->wr_id, .opcode = IBV_WC_SEND};
    c->recv.entries[c->recv.count++] = (struct ibv_wc){
        .wr_id = r.id, .opcode = IBV_WC_RECV, .byte_len = r.sge.length};
    c->sent++;
    return 0;
}

static int poll_cq(struct ibv_cq *cq, int max, struct ibv_wc *out) {
    struct queue *q = (struct queue *)cq;
    if (max < 1 || !out) return -1;
    if (mode == fail_poll) {
        injected = 1;
        return -1;
    }
    // One path reports fewer completions at a time and sometimes has none ready.
    if (cq->context == &paths[1].context) {
        if (++q->polls % 3 == 1) return 0;
        if (max > 3) max = 3;
    }
    int n = max < q->count ? max : q->count;
    if (!n) return 0;
    memcpy(out, q->entries, n * sizeof(*out));
    q->count -= n;
    memmove(q->entries, q->entries + n, q->count * sizeof(*out));
    if ((mode == bad_recv_status && out->opcode == IBV_WC_RECV) ||
        (mode == bad_send_status && out->opcode == IBV_WC_SEND)) {
        out->status = IBV_WC_LOC_LEN_ERR;
        injected = 1;
    } else if (mode == short_recv && out->opcode == IBV_WC_RECV) {
        out->byte_len--;
        injected = 1;
    } else if (mode == bad_id && out->opcode == IBV_WC_RECV) {
        out->wr_id++;
        injected = 1;
    } else if (mode == bad_opcode && out->opcode == IBV_WC_SEND) {
        out->opcode = IBV_WC_RECV;
        injected = 1;
    }
    return n;
}

struct ibv_context *ibv_open_device(struct ibv_device *device) {
    if (!lists || (device != devices && device != devices + 1)) return NULL;
    int index = device - devices;
    struct path *p = paths + index;
    if (p->context.device || index >= path_count) return NULL;
    *p = (struct path){.index = index, .context = {.device = device,
        .ops = {.post_recv = post_recv, .post_send = post_send, .poll_cq = poll_cq}}};
    return &p->context;
}

int ibv_query_port(struct ibv_context *ctx, uint8_t port, struct _compat_ibv_port_attr *out) {
    struct path *p = (struct path *)ctx;
    if (port != 1 + p->index) return EINVAL;
    struct ibv_port_attr attr = {.state = IBV_PORT_ACTIVE, .link_layer = IBV_LINK_LAYER_ETHERNET,
                                 .active_mtu = p->index ? IBV_MTU_1024 : IBV_MTU_2048};
    // The exported function writes only the original prefix through flags.
    memcpy(out, &attr, offsetof(struct ibv_port_attr, flags) + 1);
    p->port_checked = 1;
    return 0;
}

static union ibv_gid gid(int index, int peer) {
    return (union ibv_gid){.raw = {[10] = 255, 255, 127, 0, 0, 1 + 2 * index + peer}};
}

int ibv_query_gid(struct ibv_context *ctx, uint8_t port, int index, union ibv_gid *out) {
    struct path *p = (struct path *)ctx;
    if (port != 1 + p->index || index != (p->index ? 201 : 3)) return EINVAL;
    *out = gid(p->index, 0);
    p->gid_checked = 1;
    return 0;
}

struct ibv_pd *ibv_alloc_pd(struct ibv_context *ctx) {
    struct path *p = (struct path *)ctx;
    if (!p->port_checked || !p->gid_checked || p->pd.context) return NULL;
    p->pd.context = ctx;
    return &p->pd;
}

struct ibv_mr *ibv_reg_mr(struct ibv_pd *pd, void *addr, size_t length, int access) {
    struct path *p = (struct path *)pd->context;
    if (p->mr.pd || addr != host || length != size || access != IBV_ACCESS_LOCAL_WRITE) return NULL;
    p->mr = (struct ibv_mr){.pd = pd, .addr = addr, .length = length, .lkey = 0xabc000 + p->index};
    return &p->mr;
}

struct ibv_cq *ibv_create_cq(struct ibv_context *ctx, int n, void *user,
                             struct ibv_comp_channel *channel, int vector) {
    struct path *p = (struct path *)ctx;
    if (user || channel || vector || n < depth || p->created >= peers) return NULL;
    struct connection *c = &p->connections[p->created];
    if (c->recv.cq.context) return NULL;
    struct queue *q = c->send.cq.context ? &c->recv : &c->send;
    q->owner = &c->qp;
    q->cq.context = ctx;
    return &q->cq;
}

struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *a) {
    struct path *p = (struct path *)pd->context;
    if (p->created >= peers) return NULL;
    struct connection *c = &p->connections[p->created];
    if (c->qp.pd || !p->mr.pd || a->send_cq != &c->send.cq || a->recv_cq != &c->recv.cq ||
        a->qp_type != IBV_QPT_RC || a->sq_sig_all || a->srq ||
        a->cap.max_send_sge != 1 || a->cap.max_recv_sge != 1 ||
        a->cap.max_send_wr != depth || a->cap.max_recv_wr != depth) return NULL;
    if (mode == fail_qp && p->index == 1) {
        injected = 1;
        return NULL;
    }
    c->index = p->created++;
    c->qp = (struct ibv_qp){.context = pd->context, .pd = pd, .qp_num = 0x123400 + 2 * c->index + p->index,
                             .send_cq = a->send_cq, .recv_cq = a->recv_cq};
    return &c->qp;
}

int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask) {
    struct path *p = (struct path *)qp->context;
    struct connection *c = (struct connection *)qp;
    struct ibv_ah_attr *ah = &a->ah_attr;
    // Rank one has peers zero, two and three in that order.
    union ibv_gid peer = gid(p->index, c->index ? c->index + 2 : 1);
    if (a->qp_state != qp->state + 1) return EINVAL;
    switch (a->qp_state) {
    case IBV_QPS_INIT:
        if (mask != (IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) ||
            a->pkey_index || a->port_num != 1 + p->index || a->qp_access_flags) return EINVAL;
        break;
    case IBV_QPS_RTR:
        if (mask != (IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                     IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) ||
            c->count != depth || a->path_mtu != (p->index ? IBV_MTU_1024 : IBV_MTU_512) ||
            a->dest_qp_num != (qp->qp_num ^ 0x100000) || a->max_dest_rd_atomic != 1 ||
            a->min_rnr_timer != 12 || !ah->is_global || ah->port_num != 1 + p->index ||
            ah->grh.sgid_index != (p->index ? 201 : 3) || !ah->grh.hop_limit ||
            memcmp(&ah->grh.dgid, &peer, sizeof(peer))) return EINVAL;
        c->psn = a->rq_psn ^ 0x100000;
        break;
    case IBV_QPS_RTS:
        if (mask != (IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                     IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) ||
            a->sq_psn != c->psn || c->psn > 0xffffff || a->max_rd_atomic != 1 ||
            a->timeout != 14 || a->retry_cnt != 6 || a->rnr_retry != 7) return EINVAL;
        break;
    default:
        return EINVAL;
    }
    qp->state = a->qp_state;
    return 0;
}

int ibv_destroy_qp(struct ibv_qp *qp) {
    struct path *p = (struct path *)qp->context;
    struct connection *c = (struct connection *)qp;
    if (!qp->pd) return EINVAL;
    int expected = peers == 1 ? 40 + 90 + 2 : 35 + 3;
    if (c->sent == expected && !c->recv.count && !c->send.count && c->count == depth)
        completed |= 1 << (c->index * path_count + p->index);
    qp->pd = NULL;
    return 0;
}

int ibv_destroy_cq(struct ibv_cq *cq) {
    if (!cq->context || ((struct queue *)cq)->owner->pd) return EINVAL;
    cq->context = NULL;
    return 0;
}

int ibv_dereg_mr(struct ibv_mr *mr) {
    if (!mr->pd) return EINVAL;
    struct path *p = (struct path *)mr->pd->context;
    for (int i = 0; i < peers; i++)
        if (p->connections[i].qp.pd) return EINVAL;
    mr->pd = NULL;
    return 0;
}

int ibv_dealloc_pd(struct ibv_pd *pd) {
    if (!pd->context || ((struct path *)pd->context)->mr.pd) return EINVAL;
    pd->context = NULL;
    return 0;
}

int ibv_close_device(struct ibv_context *ctx) {
    struct path *p = (struct path *)ctx;
    if (!ctx->device || p->pd.context) return EINVAL;
    for (int i = 0; i < peers; i++)
        if (p->connections[i].send.cq.context || p->connections[i].recv.cq.context) return EINVAL;
    ctx->device = NULL;
    return 0;
}

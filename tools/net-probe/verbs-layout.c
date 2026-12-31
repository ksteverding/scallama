#include <infiniband/verbs.h>
#include <stddef.h>
#include <stdio.h>

#define VALUE(name, expr) printf(#name "=%lld\n", (long long)(expr))
#define FIELD(name, type, member) VALUE(name, offsetof(struct type, member))

int main(void) {
    VALUE(SYSFS_NAME_MAX, IBV_SYSFS_NAME_MAX);
    VALUE(CONTEXT_SIZE, sizeof(struct ibv_context));
    VALUE(OPS_SIZE, sizeof(struct ibv_context_ops));
    FIELD(OPS, ibv_context, ops);
    FIELD(POLL_CQ, ibv_context, ops.poll_cq);
    FIELD(POST_SEND, ibv_context, ops.post_send);
    FIELD(POST_RECV, ibv_context, ops.post_recv);

    VALUE(PORT_SIZE, sizeof(struct ibv_port_attr));
    FIELD(PORT_STATE, ibv_port_attr, state);
    FIELD(ACTIVE_MTU, ibv_port_attr, active_mtu);
    FIELD(LINK_LAYER, ibv_port_attr, link_layer);
    VALUE(GID_SIZE, sizeof(union ibv_gid));
    VALUE(MR_SIZE, sizeof(struct ibv_mr));
    FIELD(LKEY, ibv_mr, lkey);

    VALUE(INIT_SIZE, sizeof(struct ibv_qp_init_attr));
    VALUE(CAP_SIZE, sizeof(struct ibv_qp_cap));
    FIELD(CAP, ibv_qp_init_attr, cap);
    FIELD(SEND_CQ, ibv_qp_init_attr, send_cq);
    FIELD(RECV_CQ, ibv_qp_init_attr, recv_cq);
    FIELD(MAX_SEND_WR, ibv_qp_init_attr, cap.max_send_wr);
    FIELD(MAX_RECV_WR, ibv_qp_init_attr, cap.max_recv_wr);
    FIELD(MAX_SEND_SGE, ibv_qp_init_attr, cap.max_send_sge);
    FIELD(MAX_RECV_SGE, ibv_qp_init_attr, cap.max_recv_sge);
    FIELD(QP_TYPE, ibv_qp_init_attr, qp_type);
    VALUE(QP_SIZE, sizeof(struct ibv_qp));
    FIELD(QP_NUM, ibv_qp, qp_num);

    VALUE(ATTR_SIZE, sizeof(struct ibv_qp_attr));
    VALUE(AH_SIZE, sizeof(struct ibv_ah_attr));
    FIELD(AH, ibv_qp_attr, ah_attr);
    VALUE(ROUTE_SIZE, sizeof(struct ibv_global_route));
    FIELD(ROUTE, ibv_qp_attr, ah_attr.grh);
    FIELD(STATE, ibv_qp_attr, qp_state);
    FIELD(PATH_MTU, ibv_qp_attr, path_mtu);
    FIELD(RQ_PSN, ibv_qp_attr, rq_psn);
    FIELD(SQ_PSN, ibv_qp_attr, sq_psn);
    FIELD(DEST_QPN, ibv_qp_attr, dest_qp_num);
    FIELD(DGID, ibv_qp_attr, ah_attr.grh.dgid);
    FIELD(SGID_INDEX, ibv_qp_attr, ah_attr.grh.sgid_index);
    FIELD(HOP_LIMIT, ibv_qp_attr, ah_attr.grh.hop_limit);
    FIELD(IS_GLOBAL, ibv_qp_attr, ah_attr.is_global);
    FIELD(AH_PORT, ibv_qp_attr, ah_attr.port_num);
    FIELD(MAX_RD_ATOMIC, ibv_qp_attr, max_rd_atomic);
    FIELD(MAX_DEST_RD_ATOMIC, ibv_qp_attr, max_dest_rd_atomic);
    FIELD(MIN_RNR_TIMER, ibv_qp_attr, min_rnr_timer);
    FIELD(PORT_NUM, ibv_qp_attr, port_num);
    FIELD(TIMEOUT, ibv_qp_attr, timeout);
    FIELD(RETRY_CNT, ibv_qp_attr, retry_cnt);
    FIELD(RNR_RETRY, ibv_qp_attr, rnr_retry);

    VALUE(INIT_MASK, IBV_QP_STATE | IBV_QP_ACCESS_FLAGS | IBV_QP_PKEY_INDEX | IBV_QP_PORT);
    VALUE(RTR_MASK, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                    IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    VALUE(RTS_MASK, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                    IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);

    VALUE(SGE_SIZE, sizeof(struct ibv_sge));
    FIELD(ADDR, ibv_sge, addr);
    FIELD(LENGTH, ibv_sge, length);
    FIELD(SGE_LKEY, ibv_sge, lkey);

    VALUE(SEND_SIZE, sizeof(struct ibv_send_wr));
    FIELD(SEND_ID, ibv_send_wr, wr_id);
    FIELD(SEND_LIST, ibv_send_wr, sg_list);
    FIELD(SEND_COUNT, ibv_send_wr, num_sge);
    FIELD(OPCODE, ibv_send_wr, opcode);
    FIELD(SEND_FLAGS, ibv_send_wr, send_flags);

    VALUE(RECV_SIZE, sizeof(struct ibv_recv_wr));
    FIELD(RECV_ID, ibv_recv_wr, wr_id);
    FIELD(RECV_LIST, ibv_recv_wr, sg_list);
    FIELD(RECV_COUNT, ibv_recv_wr, num_sge);

    VALUE(WC_SIZE, sizeof(struct ibv_wc));
    FIELD(WC_ID, ibv_wc, wr_id);
    FIELD(STATUS, ibv_wc, status);
    FIELD(WC_OPCODE, ibv_wc, opcode);
    FIELD(BYTE_LEN, ibv_wc, byte_len);
    return 0;
}

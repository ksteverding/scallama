package probe;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

import static java.lang.foreign.ValueLayout.*;
import static probe.VerbsAbi.*;

// The queue pair uses the ibv_mtu code. Link reports the MTU in bytes.
record PathDevice(MemorySegment context, MemorySegment pd, Link.Rdma local, int mtu) {
    private static final int IBV_PORT_ACTIVE = 4;
    private static final int IBV_LINK_LAYER_ETHERNET = 2;

    static PathDevice open(Arena arena, Resources res, Native api, Link.Rdma local) throws IOException {
        var context = openContext(arena, res, api, local.device());
        byte port = (byte)local.port();
        var attr = arena.allocate(PORT_SIZE, 8);
        api.call("ibv_query_port", context, port, attr);
        if (attr.get(JAVA_INT, PORT_STATE) != IBV_PORT_ACTIVE ||
            attr.get(JAVA_BYTE, LINK_LAYER) != IBV_LINK_LAYER_ETHERNET)
            throw new IOException("Expected an active Ethernet port on " + local.device() + " port " + local.port());
        int mtu = attr.get(JAVA_INT, ACTIVE_MTU);
        if (mtu < 1 || mtu > 5) throw new IOException("Invalid active MTU code " + mtu + " on " + local.device());

        // Link checked the interface and RoCE version in sysfs. The entry can change before we open it.
        var gid = arena.allocate(GID_SIZE, 8);
        api.call("ibv_query_gid", context, port, local.index(), gid);
        if (gid.mismatch(MemorySegment.ofArray(local.gid())) != -1)
            throw new IOException("GID changed on " + local.device() + " port " + local.port() + " index " + local.index());

        var pd = api.pointer("ibv_alloc_pd", context);
        res.add(() -> api.call("ibv_dealloc_pd", pd));
        return new PathDevice(context, pd, local, mtu);
    }

    private static MemorySegment openContext(Arena arena, Resources res, Native api, String name) throws IOException {
        var count = arena.allocate(JAVA_INT);
        var list = api.pointer("ibv_get_device_list", count);
        try {
            int size = count.get(JAVA_INT, 0);
            if (size < 0) throw new IOException("Invalid RDMA device count " + size);
            var devices = list.reinterpret(size * ADDRESS.byteSize());
            for (int i = 0; i < size; i++) {
                var device = devices.getAtIndex(ADDRESS, i);
                if (device.address() == 0) throw new IOException("Missing RDMA device at index " + i);
                var current = api.pointer("ibv_get_device_name", device);
                if (name.equals(current.reinterpret(SYSFS_NAME_MAX).getString(0))) {
                    var context = api.pointer("ibv_open_device", device);
                    res.add(() -> api.call("ibv_close_device", context));
                    return context.reinterpret(POST_RECV + ADDRESS.byteSize());
                }
            }
            throw new IOException("No RDMA device named " + name);
        } finally {
            api.call("ibv_free_device_list", list);
        }
    }
}

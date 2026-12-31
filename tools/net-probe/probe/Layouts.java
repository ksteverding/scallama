package probe;

public final class Layouts {
    public static void main(String[] args) throws ReflectiveOperationException {
        var abi = args.length == 0 ? VerbsAbi.class : switch (args[0]) {
            case "nccl" -> NcclAbi.class;
            case "socket" -> SocketAbi.class;
            default -> throw new IllegalArgumentException("Unknown ABI");
        };
        for (var field : abi.getDeclaredFields())
            System.out.println(field.getName() + "=" + field.getInt(null));
    }
}

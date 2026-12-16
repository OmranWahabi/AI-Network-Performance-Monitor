import java.net.Socket;
import java.net.InetSocketAddress;

public class LatencyCheck {
    public static void main(String[] args) throws Exception {
        String host = args.length > 0 ? args[0] : "1.1.1.1";

        for (int i = 0; i < 5; i++) {
            long start = System.nanoTime();

            try (Socket socket = new Socket()) {
                socket.connect(new InetSocketAddress(host, 443), 3000);
                double latency = (System.nanoTime() - start) / 1e6;
                System.out.printf("TCP latency: %.2f ms%n", latency);
            }

            Thread.sleep(1000);
        }
    }
}

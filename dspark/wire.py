"""One persistent TCP stream, one outstanding request, synthetic examples only."""

import socket
import torch


def exchange(kv, pending, offsets, run, capture):
    req = kv.numel() * 2 + 16
    host = torch.empty(req, dtype=torch.uint8, pin_memory=True)
    response = torch.empty(56, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty_like(host, device=kv.device)

    def byteview(t):
        return t.flatten().view(torch.uint8)

    def serve():
        byteview(kv).copy_(dev[:-16])
        byteview(pending).copy_(dev[-16:-8])
        byteview(offsets).copy_(dev[-8:])
        _, ids, q, valid = run()
        probs = q.gather(-1, ids.unsqueeze(-1)).flatten()
        return torch.cat((byteview(ids.int()), byteview(probs))), valid, q

    examples = []
    for i in range(2):
        if i:
            kv.mul_(-1)
            pending.fill_(1771)
            offsets.fill_(28)
        dev.copy_(torch.cat((byteview(kv), byteview(pending), byteview(offsets))))
        out, valid, _ = serve()
        assert valid.all()
        examples.append((dev.clone(), out.clone()))
    graph, (out, valid, q) = capture(serve)
    for frame, expected in examples:
        dev.copy_(frame)
        graph.replay()
        assert valid.all() and torch.equal(expected, out)
    assert not torch.equal(examples[0][1], examples[1][1])
    with socket.socket() as listener:
        listener.bind(("192.0.2.10", 0))
        listener.listen(1)
        listener.settimeout(90)
        print("PORT", listener.getsockname()[1], flush=True)
        sock, peer = listener.accept()
    with sock:
        if peer[0] != "192.0.2.13":
            raise ValueError(peer)
        sock.settimeout(20)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        trial(sock, host, response, dev, graph, out, examples, [0, 1, 1, 0])
        # One outstanding block. Repeat lookups against its last retained Q.
        dev.copy_(examples[-1][0])
        graph.replay()
        lookup(sock, q[0], capture)
    print("wire passed", flush=True)


def trial(sock, host, response, dev, graph, out, examples, modes):
    request_view = memoryview(host.numpy())
    reply_view = memoryview(response.numpy())

    for frame, expected in examples:
        sock.sendall(frame.cpu().numpy().tobytes() + expected.cpu().numpy().tobytes())
    for mode in modes:
        if sock.recv(1) != bytes([mode]):
            raise ValueError("wrong trial")
        for j in range(330):
            left = request_view
            while len(left):
                n = sock.recv_into(left)
                if not n:
                    raise EOFError()
                left = left[n:]
            dev.copy_(host, non_blocking=True)
            if mode:
                graph.replay()
                result = out
            else:
                result = examples[j % 2][1]
            response.copy_(result, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            sock.sendall(reply_view)


def lookup(sock, q, capture):
    # The target has exactly 20 possible tokens at the rejected position.
    # Keep its probabilities local. Only query Q at those token IDs.
    host = torch.empty(21 * 4, dtype=torch.uint8, pin_memory=True)
    response = torch.empty(20 * 4, dtype=torch.uint8, pin_memory=True)
    dev = torch.zeros_like(host, device=q.device)

    def query():
        ids = dev.view(torch.int32).long()
        index = ids[0].clamp(0, 6) * q.shape[-1] + ids[1:].clamp(0, q.shape[-1] - 1)
        return q.flatten().index_select(0, index).view(torch.uint8)

    g, out = capture(query)
    examples = []
    for row in range(7):
        # Independent dense reference and mixed-sign residuals on real proposal probabilities.
        top = q[row].topk(20).indices
        p = q[row, top].flip(0)
        p[0] *= 1e-6
        p = p / p.sum()
        full = torch.zeros_like(q[row]).scatter_(0, top, p)
        dense = (full - q[row]).clamp_min(0)
        frame = torch.cat((top.new_tensor([row]), top)).int().view(torch.uint8)
        dev.copy_(frame)
        g.replay()
        gathered = out.view(torch.float32)
        torch.testing.assert_close(gathered, q[row, top], atol=0, rtol=0)
        delta = (p - gathered).clamp_min(0)
        assert delta.sum() > 0 and (delta == 0).any()
        sparse = torch.zeros_like(dense).scatter_(0, top, delta)
        torch.testing.assert_close(sparse, dense, atol=0, rtol=0)
        torch.testing.assert_close(
            delta / delta.sum(), dense[top] / dense.sum(), rtol=1e-6, atol=1e-7
        )
        if row in (0, 6):
            examples.append((frame, out.clone()))
    print("7 sparse corrections passed", flush=True)
    trial(sock, host, response, dev, g, out, examples, [2, 2])

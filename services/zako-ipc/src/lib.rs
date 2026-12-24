pub mod codec;
pub mod frame;
pub mod transport;

pub use codec::{
    TokenLogprob,
    decode_frame, decode_payload_ref, encode_frame, encode_payload, AddRequest, DoneStats, KvDelta,
    ReadyInfo, ZkipFrame, ZkipMessage, ZkipPayloadRef,
};
pub use frame::{
    FLAG_LOGPROBS, FLAG_DISABLE_LORA, MAX_TOP_LOGPROBS,
    AddHeader, Opcode, ZkipError, ZkipHeader, ADD_HEADER_LEN, DONE_PAYLOAD_LEN, FLAG_CANCELLED,
    FLAG_HAS_GRAMMAR, GRAMMAR_MODE_JSON_OBJECT, GRAMMAR_MODE_JSON_VALUE, GRAMMAR_MODE_NONE,
    GRAMMAR_MODE_TOOL_CALL_GEMMA4, GRAMMAR_MODE_TOOL_CALL_QWEN, FLAG_HAS_VIS_SHM, FLAG_IN_THINK, KV_DELTA_HEADER_LEN, READY_PAYLOAD_LEN,
    ZKIP_HEADER_LEN, ZKIP_MAGIC, ZKIP_MAGIC_LE, ZKIP_MAX_PAYLOAD, ZKIP_VERSION,
};
pub use transport::{ZkipClient, ZkipConn, ZkipReader, ZkipServer, ZkipWriter};

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::BytesMut;
    use std::hint::black_box;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Instant;

    fn sample_add(n_prompt: usize) -> AddRequest {
        let mut prompt_ids = Vec::with_capacity(n_prompt);
        for i in 0..n_prompt {
            prompt_ids.push((i as u32).wrapping_mul(2654435761) & 0x0003_FFFF);
        }
        AddRequest {
            max_new: 4096,
            temperature: 0.7,
            think_temperature: 0.6,
            top_p: 0.95,
            min_p: 0.05,
            top_k: 40,
            presence_penalty: 0.1,
            frequency_penalty: 0.2,
            repetition_penalty: 1.05,
            seed: 0x0123_4567_89AB_CDEF,
            think_budget: 2048,
            grammar_mode: 2,
            mode_id: 1,
            stop_ids: vec![151645, 151643, 2],
            prompt_ids,
            vis_shm: "/zako_vis_shm_0_42".to_owned(),
            schema_keys: "answer,confidence,citations".to_owned(),
            top_logprobs: 0,
        }
    }

    #[test]
    fn header_and_add_header_layout() {
        assert_eq!(std::mem::size_of::<ZkipHeader>(), 24);
        assert_eq!(std::mem::size_of::<AddHeader>(), 64);
        assert_eq!(u32::from_le_bytes(ZKIP_MAGIC), ZKIP_MAGIC_LE);

        let hdr = ZkipHeader::new(Opcode::Tok, 0x1122_3344_5566_7788, 16, FLAG_IN_THINK);
        let raw = hdr.to_bytes();
        assert_eq!(&raw[0..4], b"ZKIP");
        assert_eq!(u16::from_le_bytes([raw[4], raw[5]]), 1);
        assert_eq!(u16::from_le_bytes([raw[6], raw[7]]), 0x82);
        assert_eq!(
            u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            0x1122_3344_5566_7788
        );
        assert_eq!(u32::from_le_bytes(raw[16..20].try_into().unwrap()), 16);
        assert_eq!(
            u32::from_le_bytes(raw[20..24].try_into().unwrap()),
            FLAG_IN_THINK
        );
        assert_eq!(ZkipHeader::from_bytes(&raw).unwrap(), hdr);
    }

    #[test]
    fn roundtrip_all_opcodes() {
        let frames = vec![
            ZkipFrame::new(
                1,
                FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR,
                ZkipMessage::Add(sample_add(128)),
            ),
            ZkipFrame::new(2, FLAG_CANCELLED, ZkipMessage::Cancel),
            ZkipFrame::new(3, 0, ZkipMessage::Ping(b"ping-payload-123".to_vec())),
            ZkipFrame::new(4, 0, ZkipMessage::Quit),
            ZkipFrame::new(5, 0, ZkipMessage::Park),
            ZkipFrame::new(6, 0, ZkipMessage::Resume),
            ZkipFrame::new(
                7,
                0,
                ZkipMessage::Ready(ReadyInfo {
                    max_slots: 8,
                    max_ctx: 131_072,
                    caps_flags: 0x0000_000F,
                }),
            ),
            ZkipFrame::new(8, FLAG_IN_THINK, ZkipMessage::Tok(vec![101, 202, 303, 404])),
            ZkipFrame::new(
                9,
                0,
                ZkipMessage::Done(DoneStats {
                    completion_tokens: 512,
                    cached_tokens: 8192,
                    prefill_tps: 4123.5,
                    decode_tps: 110.48,
                    avg_accept: 3.125,
                    prefix_hit_ns: 987_654_321,
                    vram_mib: 24_626.25,
                    think_loop_cuts: 0,
                }),
            ),
            ZkipFrame::new(
                10,
                0,
                ZkipMessage::Err {
                    code: 422,
                    message: "context limit exceeded".to_owned(),
                },
            ),
            ZkipFrame::new(11, 0, ZkipMessage::Pong(b"ping-payload-123".to_vec())),
            ZkipFrame::new(
                12,
                0,
                ZkipMessage::KvDelta(KvDelta {
                    clear: true,
                    inserted: vec![0xAAAA_BBBB_CCCC_DDDD, 0x1111_2222_3333_4444],
                    evicted: vec![0x9999_8888_7777_6666],
                }),
            ),
            ZkipFrame::new(13, 0, ZkipMessage::Parked),
            ZkipFrame::new(14, 0, ZkipMessage::Resumed),
        ];

        let mut buf = BytesMut::new();
        for f in &frames {
            encode_frame(f, &mut buf).unwrap();
            let hdr_arr: &[u8; ZKIP_HEADER_LEN] = buf[..ZKIP_HEADER_LEN].try_into().unwrap();
            let hdr = ZkipHeader::from_bytes(hdr_arr).unwrap();
            let decoded = decode_frame(&hdr, &buf[ZKIP_HEADER_LEN..]).unwrap();
            assert_eq!(&decoded, f);
        }
    }

    #[test]
    fn roundtrip_add_131k_prompt_and_vis_shm() {
        let req = sample_add(131_072);
        let frame = ZkipFrame::new(
            42,
            FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR,
            ZkipMessage::Add(req.clone()),
        );
        let mut buf = BytesMut::new();
        encode_frame(&frame, &mut buf).unwrap();

        let expected_payload =
            ADD_HEADER_LEN + req.stop_ids.len() * 4 + req.prompt_ids.len() * 4 + req.vis_shm.len() + req.schema_keys.len();
        assert_eq!(buf.len(), ZKIP_HEADER_LEN + expected_payload);

        let hdr_arr: &[u8; ZKIP_HEADER_LEN] = buf[..ZKIP_HEADER_LEN].try_into().unwrap();
        let hdr = ZkipHeader::from_bytes(hdr_arr).unwrap();
        assert_eq!(hdr.payload_len as usize, expected_payload);

        let decoded = decode_frame(&hdr, &buf[ZKIP_HEADER_LEN..]).unwrap();
        assert_eq!(decoded, frame);
    }

    #[test]
    fn reject_oversize_and_invalid_frames() {
        // Oversize header (> 16 MiB)
        let mut raw = ZkipHeader::new(Opcode::Ping, 1, 0, 0).to_bytes();
        raw[16..20].copy_from_slice(&(ZKIP_MAX_PAYLOAD + 1).to_le_bytes());
        assert!(matches!(
            ZkipHeader::from_bytes(&raw),
            Err(ZkipError::PayloadTooLarge(_))
        ));

        // Oversize encode
        let huge = ZkipFrame::new(
            1,
            0,
            ZkipMessage::Ping(vec![0u8; (ZKIP_MAX_PAYLOAD as usize) + 1]),
        );
        let mut buf = BytesMut::new();
        assert!(matches!(
            encode_frame(&huge, &mut buf),
            Err(ZkipError::PayloadTooLarge(_))
        ));

        // Bad magic
        let mut bad_magic = ZkipHeader::new(Opcode::Quit, 1, 0, 0).to_bytes();
        bad_magic[0] = b'X';
        assert!(matches!(
            ZkipHeader::from_bytes(&bad_magic),
            Err(ZkipError::InvalidMagic(_))
        ));

        // Bad version
        let mut bad_ver = ZkipHeader::new(Opcode::Quit, 1, 0, 0).to_bytes();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            ZkipHeader::from_bytes(&bad_ver),
            Err(ZkipError::UnsupportedVersion(2))
        ));

        // Unknown opcode
        let mut bad_op = ZkipHeader::new(Opcode::Quit, 1, 0, 0).to_bytes();
        bad_op[6..8].copy_from_slice(&0x00FFu16.to_le_bytes());
        assert!(matches!(
            ZkipHeader::from_bytes(&bad_op),
            Err(ZkipError::UnknownOpcode(0x00FF))
        ));

        // Truncated TOK payload
        let tok_hdr = ZkipHeader::new(Opcode::Tok, 1, 4, 0);
        let bad_tok_payload = [2u8, 0, 0, 0]; // claims count=2 (needs 12 bytes)
        assert!(matches!(
            decode_frame(&tok_hdr, &bad_tok_payload),
            Err(ZkipError::TruncatedPayload { .. })
        ));

        // Invalid UTF-8 in ERR
        let err_hdr = ZkipHeader::new(Opcode::Err, 1, 4, 0);
        let bad_utf8 = [1u8, 0, 0xFF, 0xFE];
        assert!(matches!(
            decode_frame(&err_hdr, &bad_utf8),
            Err(ZkipError::InvalidUtf8(_))
        ));
    }

    #[tokio::test]
    async fn uds_server_client_roundtrip_and_drop_cleanup() {
        let server = ZkipServer::bind_slot(99).unwrap();
        let sock_path = server.path().to_path_buf();
        assert!(sock_path.exists());
        let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let server_task = tokio::spawn(async move {
            let mut conn = server.accept().await.unwrap();
            conn.write_frame(&ZkipFrame::new(
                0,
                0,
                ZkipMessage::Ready(ReadyInfo {
                    max_slots: 4,
                    max_ctx: 131_072,
                    caps_flags: 0x7,
                }),
            ))
            .await
            .unwrap();

            loop {
                let frame = conn.read_frame().await.unwrap();
                match frame.message {
                    ZkipMessage::Ping(data) => {
                        conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Pong(data)))
                            .await
                            .unwrap();
                    }
                    ZkipMessage::Add(req) => {
                        assert_eq!(req.prompt_ids.len(), 131_072);
                        assert_eq!(req.vis_shm, "/zako_vis_shm_0_42");
                        conn.write_frame(&ZkipFrame::new(
                            frame.req_id,
                            FLAG_IN_THINK,
                            ZkipMessage::Tok(vec![10, 20, 30]),
                        ))
                        .await
                        .unwrap();
                        conn.write_frame(&ZkipFrame::new(
                            frame.req_id,
                            0,
                            ZkipMessage::KvDelta(KvDelta {
                                clear: false,
                                inserted: vec![1, 2],
                                evicted: vec![3],
                            }),
                        ))
                        .await
                        .unwrap();
                        conn.write_frame(&ZkipFrame::new(
                            frame.req_id,
                            0,
                            ZkipMessage::Done(DoneStats {
                                completion_tokens: 3,
                                cached_tokens: 131_072,
                                prefill_tps: 3500.0,
                                decode_tps: 96.5,
                                avg_accept: 3.1,
                                prefix_hit_ns: 45_000,
                                vram_mib: 24_050.0,
                                think_loop_cuts: 0,
                            }),
                        ))
                        .await
                        .unwrap();
                    }
                    ZkipMessage::Park => {
                        conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Parked))
                            .await
                            .unwrap();
                    }
                    ZkipMessage::Resume => {
                        conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Resumed))
                            .await
                            .unwrap();
                    }
                    ZkipMessage::Quit => break,
                    _ => {}
                }
            }
            drop(server);
        });

        let mut client = ZkipClient::connect(&sock_path).await.unwrap();
        let ready = client.read_frame().await.unwrap();
        assert!(matches!(
            ready.message,
            ZkipMessage::Ready(ReadyInfo {
                max_slots: 4,
                max_ctx: 131_072,
                caps_flags: 0x7
            })
        ));

        client.send_ping(1, b"hello".to_vec()).await.unwrap();
        let pong = client.read_frame().await.unwrap();
        assert_eq!(pong.message, ZkipMessage::Pong(b"hello".to_vec()));

        client
            .send_add(2, FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR, sample_add(131_072))
            .await
            .unwrap();
        let tok = client.read_frame().await.unwrap();
        assert_eq!(tok.flags, FLAG_IN_THINK);
        assert_eq!(tok.message, ZkipMessage::Tok(vec![10, 20, 30]));
        let kv = client.read_frame().await.unwrap();
        assert!(matches!(kv.message, ZkipMessage::KvDelta(_)));
        let done = client.read_frame().await.unwrap();
        assert!(matches!(done.message, ZkipMessage::Done(_)));

        client.send_park(3).await.unwrap();
        assert_eq!(client.read_frame().await.unwrap().message, ZkipMessage::Parked);
        client.send_resume(4).await.unwrap();
        assert_eq!(client.read_frame().await.unwrap().message, ZkipMessage::Resumed);
        client.send_quit(5).await.unwrap();

        server_task.await.unwrap();
        assert!(!sock_path.exists(), "socket must be unlinked on Drop");
    }

    #[tokio::test]
    async fn bench_codec_and_rust_uds_rtt() {
        // 1) TOK frame encode + zero-copy decode ns/frame
        let tok_frame = ZkipFrame::new(7, FLAG_IN_THINK, ZkipMessage::Tok(vec![1001, 1002, 1003, 1004]));
        let mut buf = BytesMut::with_capacity(256);
        let iters = 200_000u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            encode_frame(black_box(&tok_frame), &mut buf).unwrap();
            let hdr_arr: &[u8; ZKIP_HEADER_LEN] = buf[..ZKIP_HEADER_LEN].try_into().unwrap();
            let hdr = ZkipHeader::from_bytes(hdr_arr).unwrap();
            let view = decode_payload_ref(&hdr, &buf[ZKIP_HEADER_LEN..]).unwrap();
            black_box(view);
        }
        let tok_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        // 2) 131K prompt ADD encode + decode latency
        let add_frame = ZkipFrame::new(
            42,
            FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR,
            ZkipMessage::Add(sample_add(131_072)),
        );
        let mut add_buf = BytesMut::with_capacity(600_000);
        let add_iters = 200u64;
        let t1 = Instant::now();
        for _ in 0..add_iters {
            encode_frame(black_box(&add_frame), &mut add_buf).unwrap();
            black_box(add_buf.len());
        }
        let add_enc_us = t1.elapsed().as_nanos() as f64 / (add_iters as f64 * 1000.0);

        let hdr_arr: &[u8; ZKIP_HEADER_LEN] = add_buf[..ZKIP_HEADER_LEN].try_into().unwrap();
        let hdr = ZkipHeader::from_bytes(hdr_arr).unwrap();
        let t2 = Instant::now();
        for _ in 0..add_iters {
            let decoded = decode_frame(&hdr, black_box(&add_buf[ZKIP_HEADER_LEN..])).unwrap();
            black_box(decoded);
        }
        let add_dec_us = t2.elapsed().as_nanos() as f64 / (add_iters as f64 * 1000.0);

        // 3) Rust <-> Rust UDS PING/PONG RTT
        let server = ZkipServer::bind_path(format!(
            "/dev/shm/zako_ipc_test_rtt_{}.sock",
            std::process::id()
        ))
        .unwrap();
        let sock_path = server.path().to_path_buf();
        let srv = tokio::spawn(async move {
            let mut conn = server.accept().await.unwrap();
            while let Ok(frame) = conn.read_frame().await {
                match frame.message {
                    ZkipMessage::Ping(d) => {
                        conn.write_frame(&ZkipFrame::new(frame.req_id, 0, ZkipMessage::Pong(d)))
                            .await
                            .unwrap();
                    }
                    ZkipMessage::Quit => break,
                    _ => {}
                }
            }
        });

        let mut client = ZkipClient::connect(&sock_path).await.unwrap();
        let rtt_iters = 5_000u64;
        let ping_frame = ZkipFrame::new(1, 0, ZkipMessage::Ping(vec![0x5A; 16]));
        // warmup
        for _ in 0..100 {
            client.write_frame(&ping_frame).await.unwrap();
            let _ = client.read_frame().await.unwrap();
        }
        let t3 = Instant::now();
        for _ in 0..rtt_iters {
            client.write_frame(&ping_frame).await.unwrap();
            let pong = client.read_frame().await.unwrap();
            black_box(pong);
        }
        let rtt_ns = t3.elapsed().as_nanos() as f64 / rtt_iters as f64;
        client.send_quit(99).await.unwrap();
        srv.await.unwrap();

        eprintln!(
            "RUST_BENCH: tok_enc_dec_ref={:.1} ns/frame | add_131k_enc={:.1} us | add_131k_dec={:.1} us | rust_uds_rtt={:.0} ns ({:.2} us)",
            tok_ns, add_enc_us, add_dec_us, rtt_ns, rtt_ns / 1000.0
        );
    }

    /// Cross-language integration server driven by `test_ipc_uds --cross-lang <sock>`.
    #[tokio::test]
    #[ignore]
    async fn cross_lang_rust_server() {
        let sock = std::env::var("ZAKO_IPC_TEST_SOCK")
            .expect("ZAKO_IPC_TEST_SOCK env var required");
        let server = ZkipServer::bind_path(&sock).unwrap();
        eprintln!("CROSS_LANG_SERVER_READY {}", server.path().display());
        let mut conn = server.accept().await.unwrap();

        // 1) Engine (C++) sends READY first, worker (Rust) verifies it.
        let ready = conn.read_frame().await.unwrap();
        assert_eq!(
            ready.message,
            ZkipMessage::Ready(ReadyInfo {
                max_slots: 8,
                max_ctx: 131_072,
                caps_flags: 0x0000_000F,
            })
        );

        // 2) Worker sends ADD (131,072 prompt tokens + vis_shm + schema_keys + stops).
        let add_req = sample_add(131_072);
        conn.write_frame(&ZkipFrame::new(
            1001,
            FLAG_HAS_VIS_SHM | FLAG_HAS_GRAMMAR,
            ZkipMessage::Add(add_req),
        ))
        .await
        .unwrap();

        // 3) Engine replies TOK + KV_DELTA + DONE + ERR.
        let tok = conn.read_frame().await.unwrap();
        assert_eq!(tok.req_id, 1001);
        assert_eq!(tok.flags, FLAG_IN_THINK);
        assert_eq!(tok.message, ZkipMessage::Tok(vec![11, 22, 33, 44]));

        let kv = conn.read_frame().await.unwrap();
        assert_eq!(kv.req_id, 1001);
        assert_eq!(
            kv.message,
            ZkipMessage::KvDelta(KvDelta {
                clear: true,
                inserted: vec![0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
                evicted: vec![0x9999_AAAA_BBBB_CCCC],
            })
        );

        let done = conn.read_frame().await.unwrap();
        assert_eq!(done.req_id, 1001);
        assert_eq!(
            done.message,
            ZkipMessage::Done(DoneStats {
                completion_tokens: 256,
                cached_tokens: 131_072,
                prefill_tps: 4096.25,
                decode_tps: 112.5,
                avg_accept: 3.25,
                prefix_hit_ns: 123_456_789,
                vram_mib: 24_576.5,
                think_loop_cuts: 0,
            })
        );

        let err = conn.read_frame().await.unwrap();
        assert_eq!(err.req_id, 1002);
        assert_eq!(
            err.message,
            ZkipMessage::Err {
                code: 503,
                message: "engine busy".to_owned(),
            }
        );

        // 4) PARK -> PARKED, RESUME -> RESUMED, CANCEL
        conn.write_frame(&ZkipFrame::new(1003, 0, ZkipMessage::Park))
            .await
            .unwrap();
        assert_eq!(conn.read_frame().await.unwrap().message, ZkipMessage::Parked);

        conn.write_frame(&ZkipFrame::new(1004, 0, ZkipMessage::Resume))
            .await
            .unwrap();
        assert_eq!(conn.read_frame().await.unwrap().message, ZkipMessage::Resumed);

        conn.write_frame(&ZkipFrame::new(1005, FLAG_CANCELLED, ZkipMessage::Cancel))
            .await
            .unwrap();

        // 5) PING -> PONG RTT loop (2000 iterations)
        let ping_frame = ZkipFrame::new(2000, 0, ZkipMessage::Ping(b"rtt-check-16byte".to_vec()));
        for _ in 0..100 {
            conn.write_frame(&ping_frame).await.unwrap();
            let pong = conn.read_frame().await.unwrap();
            assert_eq!(pong.message, ZkipMessage::Pong(b"rtt-check-16byte".to_vec()));
        }
        let rtt_iters = 5_000u64;
        let t0 = Instant::now();
        for _ in 0..rtt_iters {
            conn.write_frame(&ping_frame).await.unwrap();
            let pong = conn.read_frame().await.unwrap();
            black_box(pong);
        }
        let rtt_ns = t0.elapsed().as_nanos() as f64 / rtt_iters as f64;
        eprintln!(
            "CROSS_LANG_RTT: rust_to_cpp_uds_rtt={:.0} ns ({:.2} us) over {} iters",
            rtt_ns,
            rtt_ns / 1000.0,
            rtt_iters
        );

        // 6) QUIT
        conn.write_frame(&ZkipFrame::new(9999, 0, ZkipMessage::Quit))
            .await
            .unwrap();
    }
}

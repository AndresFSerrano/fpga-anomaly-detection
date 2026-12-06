module axis_probe #(
    parameter OUT_WORDS = 2,
    parameter REVISION = 2
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:s_axis_in:m_axis_in:s_axis_out:m_axis_out, ASSOCIATED_RESET aresetn" *)
    input wire aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input wire aresetn,

    input wire [15:0] s_axi_awaddr,
    input wire s_axi_awvalid,
    output wire s_axi_awready,
    input wire [31:0] s_axi_wdata,
    input wire s_axi_wvalid,
    output wire s_axi_wready,
    output wire [1:0] s_axi_bresp,
    output reg s_axi_bvalid,
    input wire s_axi_bready,
    input wire [15:0] s_axi_araddr,
    input wire s_axi_arvalid,
    output wire s_axi_arready,
    output reg [31:0] s_axi_rdata,
    output wire [1:0] s_axi_rresp,
    output reg s_axi_rvalid,
    input wire s_axi_rready,

    input wire [63:0] s_axis_in_tdata,
    input wire [7:0] s_axis_in_tkeep,
    input wire s_axis_in_tlast,
    input wire s_axis_in_tvalid,
    output wire s_axis_in_tready,
    output wire [63:0] m_axis_in_tdata,
    output wire [7:0] m_axis_in_tkeep,
    output wire m_axis_in_tlast,
    output wire m_axis_in_tvalid,
    input wire m_axis_in_tready,

    input wire [63:0] s_axis_out_tdata,
    input wire [7:0] s_axis_out_tkeep,
    input wire s_axis_out_tlast,
    input wire s_axis_out_tvalid,
    output wire s_axis_out_tready,
    output wire [63:0] m_axis_out_tdata,
    output wire [7:0] m_axis_out_tkeep,
    output wire m_axis_out_tlast,
    output wire m_axis_out_tvalid,
    input wire m_axis_out_tready
);

    localparam [31:0] ID = 32'h50524F42;

    assign m_axis_in_tdata = s_axis_in_tdata;
    assign m_axis_in_tkeep = s_axis_in_tkeep;
    assign m_axis_in_tlast = s_axis_in_tlast;
    assign m_axis_in_tvalid = s_axis_in_tvalid;
    assign s_axis_in_tready = m_axis_in_tready;
    assign m_axis_out_tdata = s_axis_out_tdata;
    assign m_axis_out_tkeep = s_axis_out_tkeep;
    assign m_axis_out_tlast = s_axis_out_tlast;
    assign m_axis_out_tvalid = s_axis_out_tvalid;
    assign s_axis_out_tready = m_axis_out_tready;

    wire in_beat = s_axis_in_tvalid && m_axis_in_tready;
    wire in_last = in_beat && s_axis_in_tlast;
    wire out_beat = s_axis_out_tvalid && m_axis_out_tready;
    wire write = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid;
    wire read = s_axi_arvalid && !s_axi_rvalid;
    wire clear = !aresetn || write;

    reg running;
    reg done;
    reg [7:0] word;
    reg [31:0] cycle;
    reg [31:0] first_out;
    reg [31:0] last_out;
    reg [31:0] in_beats;
    reg [31:0] out_beats;
    reg [31:0] event_start;
    reg [31:0] min_interval;
    reg [31:0] max_interval;
    reg seen_last;
    reg [31:0] last_in;
    reg [31:0] gap;
    wire [31:0] interval = cycle - event_start;
    wire start = !clear && !running && in_beat;

    assign s_axi_awready = write;
    assign s_axi_wready = write;
    assign s_axi_bresp = 2'b00;
    assign s_axi_arready = read;
    assign s_axi_rresp = 2'b00;

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_bvalid <= 1'b0;
        end else if (write) begin
            s_axi_bvalid <= 1'b1;
        end else if (s_axi_bready) begin
            s_axi_bvalid <= 1'b0;
        end
    end

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_rvalid <= 1'b0;
        end else if (read) begin
            s_axi_rvalid <= 1'b1;
            case (s_axi_araddr[5:2])
                4'd0: s_axi_rdata <= {30'd0, done, running};
                4'd1: s_axi_rdata <= ID;
                4'd2: s_axi_rdata <= first_out;
                4'd3: s_axi_rdata <= last_out;
                4'd4: s_axi_rdata <= in_beats;
                4'd5: s_axi_rdata <= out_beats;
                4'd6: s_axi_rdata <= min_interval;
                4'd7: s_axi_rdata <= max_interval;
                4'd8: s_axi_rdata <= gap;
                4'd9: s_axi_rdata <= last_in;
                default: s_axi_rdata <= 32'd0;
            endcase
        end else if (s_axi_rready) begin
            s_axi_rvalid <= 1'b0;
        end
    end

    always @(posedge aclk) begin
        if (clear) begin
            running <= 1'b0;
            done <= 1'b0;
        end else if (start) begin
            running <= 1'b1;
            done <= 1'b0;
        end else if (running && out_beat && s_axis_out_tlast) begin
            running <= 1'b0;
            done <= 1'b1;
        end
    end

    always @(posedge aclk) begin
        if (clear || start) begin
            word <= 8'd0;
            cycle <= 32'd1;
            first_out <= 32'd0;
            last_out <= 32'd0;
            in_beats <= {31'd0, start};
            out_beats <= 32'd0;
            event_start <= 32'd0;
            min_interval <= 32'hFFFFFFFF;
            max_interval <= 32'd0;
            seen_last <= start && s_axis_in_tlast;
            last_in <= 32'd0;
            gap <= 32'd0;
        end else if (running) begin
            cycle <= cycle + 32'd1;
            if (in_beat) begin
                in_beats <= in_beats + 32'd1;
            end
            if (in_last && !seen_last) begin
                seen_last <= 1'b1;
                last_in <= cycle;
                if (out_beats != 32'd0) begin
                    gap <= first_out - cycle;
                end
            end
            if (out_beat) begin
                out_beats <= out_beats + 32'd1;
                last_out <= cycle;
                word <= (word == OUT_WORDS - 1) ? 8'd0 : word + 8'd1;
                if (out_beats == 32'd0) begin
                    first_out <= cycle;
                    if (seen_last) begin
                        gap <= cycle - last_in;
                    end
                end
                if (word == 8'd0) begin
                    event_start <= cycle;
                    if (out_beats != 32'd0 && interval < min_interval) begin
                        min_interval <= interval;
                    end
                    if (out_beats != 32'd0 && interval > max_interval) begin
                        max_interval <= interval;
                    end
                end
            end
        end
    end

endmodule

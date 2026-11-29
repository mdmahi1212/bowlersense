"""Build an editable, animated 14-slide PowerPoint deck (BowlSense_Class_Deck.pptx)
with native transitions, staggered float-in animations, embedded MP4 videos, and speaker notes.

Uses the blank slideMaster/theme boilerplate from Claude outputs/BowlSense_animated.pptx
and constructs fresh vector shapes, editable typography, images, and videos at 1280x720 -> EMU.
"""

from __future__ import annotations

import html
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PPTX = ROOT / "Claude outputs" / "BowlSense_animated.pptx"
ASSETS = ROOT / "presentation" / "assets"
VID_DIR = ASSETS / "videos"
IMG_DIR = ASSETS / "images"
OUT_PPTX = ROOT / "presentation" / "BowlSense_Class_Deck.pptx"

EMU_PER_PX = 9525  # 1280*9525 = 12192000, 720*9525 = 6858000

# Colors (hex without #)
BG = "0B0D12"
SURFACE = "131720"
SURFACE2 = "1B212E"
BORDER = "2A3345"
TEXT = "ECE7DC"
MUTED = "98A0B2"
ACCENT = "E5483F"
GOLD = "FFC94A"
AMBER = "F08A3C"
GOOD = "5CB37A"
CYAN = "48C3EB"
DARK_PLATE = "07090D"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def px(v: float) -> int:
    return int(round(v * EMU_PER_PX))


@dataclass
class Paragraph:
    text: str
    size_pt: float = 13.5
    color: str = TEXT
    bold: bool = False
    italic: bool = False
    font: str = "Segoe UI"
    align: str = "l"
    bullet: bool = False
    space_after_pt: float = 4.0


@dataclass
class SlideBuilder:
    idx: int
    title: str
    notes: str = ""
    shapes: list[str] = field(default_factory=list)
    anim_groups: list[tuple[int, list[int]]] = field(default_factory=list)  # (delay_ms, [spid...])
    rels: list[tuple[str, str, str]] = field(default_factory=list)  # (rid, type, target)
    video_spids: list[tuple[int, int]] = field(default_factory=list)  # (spid, dur_ms)
    media_files: list[tuple[str, Path]] = field(default_factory=list)  # (ppt/media/name, src)
    next_spid: int = 2
    next_rid: int = 2  # rId1 is slideLayout7.xml

    def _alloc_spid(self) -> int:
        s = self.next_spid
        self.next_spid += 1
        return s

    def _alloc_rid(self) -> str:
        r = f"rId{self.next_rid}"
        self.next_rid += 1
        return r

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str | None = SURFACE,
        border: str | None = BORDER,
        border_pt: float = 1.0,
        rounded: bool = True,
        radius_adj: int = 6000,
        anim_delay: int | None = None,
    ) -> int:
        spid = self._alloc_spid()
        prst = "roundRect" if rounded else "rect"
        av = f'<a:avLst><a:gd name="adj" fmla="val {radius_adj}"/></a:avLst>' if rounded else "<a:avLst/>"
        fill_xml = (
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            if fill
            else "<a:noFill/>"
        )
        ln_xml = (
            f'<a:ln w="{int(border_pt * 12700)}"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border
            else '<a:ln><a:noFill/></a:ln>'
        )
        xml = (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{spid}" name="Rect {spid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{px(x)}" y="{px(y)}"/><a:ext cx="{px(w)}" cy="{px(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}">{av}</a:prstGeom>{fill_xml}{ln_xml}</p:spPr>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>'
        )
        self.shapes.append(xml)
        if anim_delay is not None:
            self.anim_groups.append((anim_delay, [spid]))
        return spid

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        paras: list[Paragraph],
        *,
        valign: str = "t",
        pad_lr_pt: float = 6.0,
        pad_tb_pt: float = 4.0,
        anim_delay: int | None = None,
    ) -> int:
        spid = self._alloc_spid()
        lr = int(pad_lr_pt * 12700)
        tb = int(pad_tb_pt * 12700)
        p_xmls = []
        for p in paras:
            spc = int(p.space_after_pt * 100)
            b_attr = ' b="1"' if p.bold else ""
            i_attr = ' i="1"' if p.italic else ""
            sz = int(p.size_pt * 100)
            prefix = "›  " if p.bullet else ""
            if p.bullet:
                run = (
                    f'<a:r><a:rPr lang="en-US" sz="{sz}" b="1"><a:solidFill><a:srgbClr val="{ACCENT}"/></a:solidFill>'
                    f'<a:latin typeface="{esc(p.font)}"/></a:rPr><a:t>{esc(prefix)}</a:t></a:r>'
                    f'<a:r><a:rPr lang="en-US" sz="{sz}"{b_attr}{i_attr}><a:solidFill><a:srgbClr val="{p.color}"/></a:solidFill>'
                    f'<a:latin typeface="{esc(p.font)}"/></a:rPr><a:t>{esc(p.text)}</a:t></a:r>'
                )
            else:
                run = (
                    f'<a:r><a:rPr lang="en-US" sz="{sz}"{b_attr}{i_attr}><a:solidFill><a:srgbClr val="{p.color}"/></a:solidFill>'
                    f'<a:latin typeface="{esc(p.font)}"/></a:rPr><a:t>{esc(p.text)}</a:t></a:r>'
                )
            p_xmls.append(
                f'<a:p><a:pPr algn="{p.align}"><a:spcAft><a:spcPts val="{spc}"/></a:spcAft></a:pPr>{run}</a:p>'
            )
        xml = (
            f'<p:sp><p:nvSpPr><p:cNvPr id="{spid}" name="Text {spid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{px(x)}" y="{px(y)}"/><a:ext cx="{px(w)}" cy="{px(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square" anchor="{valign}" lIns="{lr}" rIns="{lr}" tIns="{tb}" bIns="{tb}"/>'
            f'<a:lstStyle/>{"".join(p_xmls)}</p:txBody></p:sp>'
        )
        self.shapes.append(xml)
        if anim_delay is not None:
            self.anim_groups.append((anim_delay, [spid]))
        return spid

    def add_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        heading: str,
        bullets: list[str],
        *,
        top_color: str = ACCENT,
        badge: str | None = None,
        anim_delay: int = 120,
        bullet_size: float = 12.2,
    ) -> None:
        sp1 = self.add_rect(x, y, w, h, fill=SURFACE, border=BORDER, border_pt=1.0, rounded=True)
        sp2 = self.add_rect(x + 12, y, w - 24, 4, fill=top_color, border=None, rounded=False)
        paras = [Paragraph(heading, size_pt=15.0, color=TEXT, bold=True, space_after_pt=8.0)]
        for b in bullets:
            paras.append(
                Paragraph(b, size_pt=bullet_size, color="D6D2C8", bullet=True, space_after_pt=5.0)
            )
        sp3 = self.add_textbox(x + 14, y + 12, w - 28, h - 18, paras, pad_lr_pt=4, pad_tb_pt=4)
        spids = [sp1, sp2, sp3]
        if badge:
            bw = max(84, len(badge) * 7.5 + 20)
            sp4 = self.add_rect(
                x + w - bw - 14, y + 14, bw, 22, fill=SURFACE2, border=top_color, border_pt=0.9, rounded=True, radius_adj=50000
            )
            sp5 = self.add_textbox(
                x + w - bw - 14,
                y + 14,
                bw,
                22,
                [Paragraph(badge, size_pt=9.5, color=top_color, bold=True, font="Consolas", align="ctr", space_after_pt=0)],
                valign="ctr",
                pad_lr_pt=2,
                pad_tb_pt=0,
            )
            spids.extend([sp4, sp5])
        self.anim_groups.append((anim_delay, spids))

    def add_badge(
        self, x: float, y: float, w: float, text: str, color: str = CYAN, anim_delay: int | None = None
    ) -> list[int]:
        sp1 = self.add_rect(x, y, w, 24, fill=SURFACE2, border=color, border_pt=1.0, rounded=True, radius_adj=50000)
        sp2 = self.add_textbox(
            x,
            y,
            w,
            24,
            [Paragraph(text, size_pt=10.0, color=color, bold=True, font="Consolas", align="ctr", space_after_pt=0)],
            valign="ctr",
            pad_lr_pt=4,
            pad_tb_pt=0,
        )
        if anim_delay is not None:
            self.anim_groups.append((anim_delay, [sp1, sp2]))
        return [sp1, sp2]

    def _fit_box(
        self, x: float, y: float, max_w: float, max_h: float, nat_w: int, nat_h: int
    ) -> tuple[float, float, float, float]:
        if nat_w <= 0 or nat_h <= 0:
            return x, y, max_w, max_h
        scale = min(max_w / nat_w, max_h / nat_h)
        fw = nat_w * scale
        fh = nat_h * scale
        return x + (max_w - fw) / 2.0, y + (max_h - fh) / 2.0, fw, fh

    def add_image(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        img_path: Path,
        media_name: str,
        *,
        anim_delay: int | None = None,
    ) -> int:
        im = cv2.imread(str(img_path))
        if im is not None:
            x, y, w, h = self._fit_box(x, y, w, h, im.shape[1], im.shape[0])
        spid = self._alloc_spid()
        rid = self._alloc_rid()
        self.rels.append(
            (rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{media_name}")
        )
        self.media_files.append((f"ppt/media/{media_name}", img_path))
        xml = (
            f'<p:pic><p:nvPicPr><p:cNvPr id="{spid}" name="{esc(media_name)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{px(x)}" y="{px(y)}"/><a:ext cx="{px(w)}" cy="{px(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
        )
        self.shapes.append(xml)
        if anim_delay is not None:
            self.anim_groups.append((anim_delay, [spid]))
        return spid

    def add_video(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        vid_path: Path,
        media_name: str,
        poster_tmp_dir: Path,
        *,
        anim_delay: int | None = 180,
    ) -> int:
        cap = cv2.VideoCapture(str(vid_path))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        x, y, w, h = self._fit_box(x, y, w, h, vw, vh)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 150
        dur_ms = max(1000, int((nframes / fps) * 1000))
        # Grab a vivid middle frame as poster thumbnail
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(nframes - 1, max(0, int(nframes * 0.45))))
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        cap.release()
        poster_path = poster_tmp_dir / f"poster_{self.idx}_{media_name}.png"
        if ok and frame is not None:
            cv2.imwrite(str(poster_path), frame)

        spid = self._alloc_spid()
        rid_p14 = self._alloc_rid()
        rid_vid = self._alloc_rid()
        rid_img = self._alloc_rid()

        self.rels.append(
            (rid_p14, "http://schemas.microsoft.com/office/2007/relationships/media", f"../media/{media_name}")
        )
        self.rels.append(
            (rid_vid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/video", f"../media/{media_name}")
        )
        poster_name = f"poster_s{self.idx}_{spid}.png"
        self.rels.append(
            (rid_img, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{poster_name}")
        )
        self.media_files.append((f"ppt/media/{media_name}", vid_path))
        self.media_files.append((f"ppt/media/{poster_name}", poster_path))

        xml = (
            f'<p:pic><p:nvPicPr><p:cNvPr id="{spid}" name="{esc(media_name)}">'
            f'<a:hlinkClick r:id="" action="ppaction://media"/></p:cNvPr>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr>'
            f'<p:nvPr><a:videoFile r:link="{rid_vid}"/><p:extLst>'
            f'<p:ext uri="{{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}}">'
            f'<p14:media xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" r:embed="{rid_p14}"/>'
            f'</p:ext></p:extLst></p:nvPr></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid_img}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{px(x)}" y="{px(y)}"/><a:ext cx="{px(w)}" cy="{px(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
        )
        self.shapes.append(xml)
        self.video_spids.append((spid, dur_ms))
        if anim_delay is not None:
            self.anim_groups.append((anim_delay, [spid]))
        return spid

    def add_header(self, kicker: str, title: str, subtitle: str | None = None) -> None:
        # Subtle top header bar + slide number pill
        self.add_rect(0, 0, 1280, 4, fill=ACCENT, border=None, rounded=False)
        self.add_textbox(
            48,
            18,
            920,
            24,
            [Paragraph(kicker.upper(), size_pt=10.5, color=CYAN, bold=True, font="Consolas", space_after_pt=0)],
            pad_lr_pt=0,
            pad_tb_pt=0,
            anim_delay=40,
        )
        self.add_textbox(
            1120,
            18,
            112,
            24,
            [Paragraph(f"SLIDE {self.idx:02d} / 14", size_pt=10.5, color=MUTED, bold=True, font="Consolas", align="r", space_after_pt=0)],
            pad_lr_pt=0,
            pad_tb_pt=0,
        )
        self.add_textbox(
            48,
            42,
            1180,
            46,
            [Paragraph(title, size_pt=28.0, color=TEXT, bold=True, font="Georgia", space_after_pt=0)],
            pad_lr_pt=0,
            pad_tb_pt=0,
            anim_delay=80,
        )
        if subtitle:
            self.add_textbox(
                48,
                88,
                1180,
                32,
                [Paragraph(subtitle, size_pt=13.5, color=MUTED, space_after_pt=0)],
                pad_lr_pt=0,
                pad_tb_pt=0,
                anim_delay=120,
            )

    def _timing_xml(self) -> str:
        if not self.anim_groups and not self.video_spids:
            return ""
        ctn_id = 1

        def next_id() -> int:
            nonlocal ctn_id
            v = ctn_id
            ctn_id += 1
            return v

        root_id = next_id()
        seq_id = next_id()
        par1_id = next_id()
        par2_id = next_id()

        effect_pars: list[str] = []
        for delay, spids in self.anim_groups:
            for spid in spids:
                g_id = next_id()
                s_id = next_id()
                f_id = next_id()
                m_id = next_id()
                effect_pars.append(
                    f'<p:par><p:cTn id="{g_id}" presetID="42" presetClass="entr" presetSubtype="0" fill="hold" nodeType="withEffect">'
                    f'<p:stCondLst><p:cond delay="{delay}"/></p:stCondLst><p:childTnLst>'
                    f'<p:set><p:cBhvr><p:cTn id="{s_id}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                    f'<p:to><p:strVal val="visible"/></p:to></p:set>'
                    f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{f_id}" dur="450"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>'
                    f'<p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{m_id}" dur="520" decel="100000" fill="hold"/>'
                    f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>ppt_y</p:attrName></p:attrNameLst></p:cBhvr>'
                    f'<p:tavLst><p:tav tm="0"><p:val><p:strVal val="#ppt_y+0.028"/></p:val></p:tav>'
                    f'<p:tav tm="100000"><p:val><p:strVal val="#ppt_y"/></p:val></p:tav></p:tavLst></p:anim>'
                    f'</p:childTnLst></p:cTn></p:par>'
                )

        media_nodes: list[str] = []
        for spid, dur_ms in self.video_spids:
            cmd_par_id = next_id()
            cmd_id = next_id()
            effect_pars.append(
                f'<p:par><p:cTn id="{cmd_par_id}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="withEffect">'
                f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="{cmd_id}" dur="{dur_ms}" fill="hold"/>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>'
            )
            mnode_id = next_id()
            media_nodes.append(
                f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{mnode_id}" repeatCount="indefinite" fill="hold" display="0">'
                f'<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>'
            )

        return (
            f'<p:timing><p:tnLst><p:par><p:cTn id="{root_id}" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="{seq_id}" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            f'<p:par><p:cTn id="{par1_id}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="{seq_id}"/></p:cond></p:stCondLst>'
            f'<p:childTnLst><p:par><p:cTn id="{par2_id}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
            f'<p:childTnLst>{"".join(effect_pars)}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
            f'</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            f'{"".join(media_nodes)}</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
        )

    def build_slide_xml(self) -> bytes:
        bg_xml = f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{BG}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        trans_xml = '<p:transition spd="med"><p:fade/></p:transition>'
        xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<p:cSld>{bg_xml}<p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}</p:spTree></p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            f'{trans_xml}{self._timing_xml()}</p:sld>'
        )
        return xml.encode("utf-8")

    def build_rels_xml(self) -> bytes:
        rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout7.xml"/>'
        ]
        for rid, rtype, target in self.rels:
            rels.append(f'<Relationship Id="{rid}" Type="{rtype}" Target="{esc(target)}"/>')
        n_rid = self._alloc_rid()
        rels.append(
            f'<Relationship Id="{n_rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="../notesSlides/notesSlide{self.idx}.xml"/>'
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>'
        ).encode("utf-8")

    def build_notes_xml(self) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="3" sz="quarter"/></p:nvPr></p:nvSpPr><p:spPr/>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:t>{esc(self.notes)}</a:t></a:r></a:p></p:txBody></p:sp>'
            '<p:sp><p:nvSpPr><p:cNvPr id="4" name="Slide Number Placeholder 3"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldNum" idx="5" sz="quarter"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
            '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
        ).encode("utf-8")

    def build_notes_rels_xml(self) -> bytes:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="../notesMasters/notesMaster1.xml"/>'
            f'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="../slides/slide{self.idx}.xml"/>'
            '</Relationships>'
        ).encode("utf-8")


def build_slides(poster_tmp: Path) -> list[SlideBuilder]:
    slides: list[SlideBuilder] = []

    # 1. Hero
    s1 = SlideBuilder(1, "Title & Vision", notes="Introduce BowlSense: 100% local cricket bowling biomechanics from raw video/photo to legality screening, 33 metrics, ball tracking, and local Ollama coaching.")
    s1.add_rect(0, 0, 1280, 5, fill=ACCENT, border=None, rounded=False)
    s1.add_textbox(54, 42, 620, 26, [Paragraph("UNIVERSITY AI PROJECT · 100% LOCAL BIOMECHANICS", size_pt=11, color=CYAN, bold=True, font="Consolas")], pad_lr_pt=0, anim_delay=60)
    s1.add_textbox(54, 72, 620, 74, [Paragraph("BowlSense", size_pt=50, color=TEXT, bold=True, font="Georgia")], pad_lr_pt=0, anim_delay=120)
    s1.add_textbox(
        54, 152, 600, 96,
        [Paragraph("Offline AI cricket bowling analysis from video & photo — skeleton tracking, elbow legality screening, 10 technique faults, Kalman ball tracking, and local LLM coaching.", size_pt=15.5, color="D6D2C8", space_after_pt=6)],
        pad_lr_pt=0, anim_delay=180,
    )
    stats = [
        ("86.9%", "Release within ±1 frame (Real test)", GOLD),
        ("88.2%", "Learned bowler selection (Real clips)", CYAN),
        ("93.8%", "Elbow legality screen (Synthetic)", GOOD),
        ("0 KB", "Cloud uploaded (127.0.0.1 only)", ACCENT),
    ]
    for i, (val, lbl, col) in enumerate(stats):
        bx = 54 + (i % 2) * 296
        by = 278 + (i // 2) * 116
        r_id = s1.add_rect(bx, by, 280, 100, fill=SURFACE, border=BORDER, rounded=True)
        t_id = s1.add_textbox(bx + 16, by + 14, 248, 76, [
            Paragraph(val, size_pt=30, color=col, bold=True, font="Georgia", space_after_pt=4),
            Paragraph(lbl, size_pt=11.5, color=MUTED, space_after_pt=0),
        ])
        s1.anim_groups.append((260 + i * 90, [r_id, t_id]))
    s1.add_badge(54, 530, 165, "YOLO11 + ByteTrack", CYAN, anim_delay=620)
    s1.add_badge(230, 530, 175, "RTMPose + MotionBERT", GOLD, anim_delay=680)
    s1.add_badge(416, 530, 195, "BiLSTM + Ollama LLM", GOOD, anim_delay=740)
    s1.add_video(680, 72, 550, 560, VID_DIR / "01_hero_bowling_hud.mp4", "vid1_hero.mp4", poster_tmp, anim_delay=180)
    s1.add_textbox(680, 640, 550, 26, [Paragraph("Live 120 fps Synthetic HUD · Auto-loops in Slide Show", size_pt=10.5, color=MUTED, font="Consolas", align="ctr")], anim_delay=260)
    slides.append(s1)

    # 2. Motivation
    s2 = SlideBuilder(2, "Motivation & Problem", notes="Three practical gaps solved by BowlSense: expensive ICC 3D labs, invisible lumbar/knee injury accumulation, and lack of internet at cricket grounds.")
    s2.add_header("02 · Problem Statement & Motivation", "Why Cricket Bowling Needs Accessible Biomechanics", "High-speed actions load joints to extremes in <150 ms — invisible to the naked eye or standard 30 fps playback.")
    s2.add_card(48, 140, 378, 430, "1. Legality Screening Gap", [
        "ICC rules permit at most 15° elbow extension between arm-horizontal and release.",
        "Official 3D motion-capture labs are costly and unavailable to club & university bowlers.",
        "Smartphone clips suffer from foreshortening, motion blur, and slow-mo timing drift.",
    ], top_color=ACCENT, badge="15° LIMIT", anim_delay=140, bullet_size=13.0)
    s2.add_card(451, 140, 378, 430, "2. Silent Injury Load", [
        "Mixed actions (>30° hip-shoulder separation) and shoulder counter-rotation drive lumbar stress.",
        "Front-knee collapse, lateral trunk flexion, and acute-to-chronic workload spikes (ACWR > 1.5) compound injury risk.",
        "Coaches need explainable risk drivers rather than opaque scores.",
    ], top_color=GOLD, badge="LUMBAR + ACWR", anim_delay=260, bullet_size=13.0)
    s2.add_card(854, 140, 378, 430, "3. Ground Reality & Privacy", [
        "Practice nets and university ovals rarely have fast cloud upload bandwidth.",
        "Players and teams prefer full ownership of raw video and medical/workload profiles.",
        "Goal: one command (python run.py) turning raw video into studio biomechanics locally.",
    ], top_color=CYAN, badge="ZERO CLOUD", anim_delay=380, bullet_size=13.0)
    b_r = s2.add_rect(48, 592, 1184, 72, fill=SURFACE, border=BORDER, rounded=True)
    b_t = s2.add_textbox(66, 606, 1148, 44, [
        Paragraph("Capture Guide:  Tripod ~10 m away · hip height · 120+ fps (60 fps hard min) · side-on for legality/stride · front-on for counter-rotation & mixed action.", size_pt=13.0, color=TEXT, bold=False)
    ])
    s2.anim_groups.append((500, [b_r, b_t]))
    slides.append(s2)

    # 3. 100% Local
    s3 = SlideBuilder(3, "100% Local & Offline", notes="Explain socket-level enforcement (BOWLSENSE_OFFLINE=1), check_urls.py static scanner, SQLite WAL, and local Ollama metrics-only coaching.")
    s3.add_header("03 · Architectural Constraint", "100% Local Execution & Hard Offline Enforcement", "After one-time model download, BowlSense runs with the network unplugged and passes full E2E tests under BOWLSENSE_OFFLINE=1.")
    s3.add_card(48, 138, 578, 255, "Socket-Level Offline Guard (offline.py)", [
        "BOWLSENSE_OFFLINE=1 patches Python socket on import: any non-loopback connection raises OfflineViolationError.",
        "scripts/check_urls.py statically scans Python, TypeScript, and YAML to forbid external URLs.",
        "Disables library telemetry (YOLO_OFFLINE=1, Ultralytics sync=False, NEXT_TELEMETRY_DISABLED=1).",
    ], top_color=CYAN, anim_delay=140)
    s3.add_card(48, 412, 578, 250, "Single-Laptop Compute + Local AI", [
        "Auto-detects NVIDIA CUDA (yolo11x + rtmpose-x + MotionBERT) and falls back cleanly to CPU.",
        "Local Ollama (llama3.1:8b / qwen2.5:3b) receives ONLY JSON metrics — never video frames.",
        "Falls back seamlessly to a deterministic template report when Ollama is stopped.",
    ], top_color=GOOD, anim_delay=260)
    s3.add_card(654, 138, 578, 524, "Local Storage & Data Sovereignty", [
        "data/bowlsense.db — SQLite 2.x + Alembic in WAL mode with 8 cascading tables.",
        "data/storage/ — UUID-named raw uploads (<uuid>.ext) with strict path-traversal rejection.",
        "models/ — SHA-256 verified weights (YOLO11, RTMPose Halpe-26, MediaPipe, BiLSTM, BiGRU).",
        "DELETE /data — one-click 'Delete all my data' wipes DB rows and media folders.",
        "CLI mode: python -m bowlsense.cli analyze clip.mp4 --out results/ needs zero web/DB.",
    ], top_color=GOLD, badge="127.0.0.1 ONLY", anim_delay=340, bullet_size=12.8)
    slides.append(s3)

    # 4. System Architecture (Editable vector diagram)
    s4 = SlideBuilder(4, "System Architecture", notes="Explain the 3-process architecture launched by run.py: Next.js UI, FastAPI with SSE & Range seeking, and the Worker claiming jobs from SQLite WAL via BEGIN IMMEDIATE.")
    s4.add_header("04 · System Architecture", "3-Process Local Architecture (SQLite WAL + SSE + Range)", "run.py migrates the DB, checks Ollama & weights, auto-picks free ports, and launches three loopback processes.")
    arch_nodes = [
        (56, 155, 320, 175, "Next.js 16 Web App", ["127.0.0.1:3000 · React 19 + Tailwind", "Upload · Dashboard · Studio · Compare", "Team · Bowlers · Evaluation · Settings"], CYAN),
        (480, 155, 320, 175, "FastAPI + Uvicorn", ["127.0.0.1:8000 · Multipart <500 MB", "SSE live progress (/sessions/{id}/events)", "HTTP 206 Range seeking (/files/{path})"], ACCENT),
        (904, 155, 320, 175, "SQLite WAL + Queue", ["data/bowlsense.db (WAL + FK ON)", "8 ORM tables + Alembic migrations", "Atomic BEGIN IMMEDIATE job claim"], GOLD),
        (56, 425, 320, 175, "Local Models + Ollama", ["models/ (ONNX + PyTorch weights)", "localhost:11434 (Ollama chat/report)", "JSON metrics only — never raw video"], GOOD),
        (480, 425, 320, 175, "Job Worker (worker.py)", ["Polls jobs every 2 s (max 3 attempts)", "Runs pipeline.run_pipeline()", "Reports stage % to DB for SSE stream"], ACCENT),
        (904, 425, 320, 175, "Local Artifact Store", ["data/storage/raw/<uuid>.mp4", "outputs/<id>/overlay.mp4 + pose.json", "keyframes/ + charts/ + report.pdf"], CYAN),
    ]
    for i, (nx, ny, nw, nh, title, lines, col) in enumerate(arch_nodes):
        s4.add_card(nx, ny, nw, nh, title, lines, top_color=col, anim_delay=120 + i * 110, bullet_size=11.8)
    # Connector bars between boxes
    conns = [
        (382, 238, 92, 5, CYAN),
        (806, 238, 92, 5, GOLD),
        (638, 336, 5, 83, ACCENT),
        (382, 510, 92, 5, GOOD),
        (806, 510, 92, 5, CYAN),
    ]
    for cx, cy, cw, ch, ccol in conns:
        s4.add_rect(cx, cy, cw, ch, fill=ccol, border=None, rounded=False, anim_delay=720)
    slides.append(s4)

    # 5. End-to-End Pipeline (Video 2)
    s5 = SlideBuilder(5, "End-to-End Pipeline", notes="Let the animated pipeline video play through all 10 stages while highlighting frame-iterator streaming and Pydantic v2 contracts.")
    s5.add_header("05 · End-to-End ML & Vision Pipeline", "10-Stage Orchestration (pipeline.run_pipeline)", "Streams frames iteratively (never loads whole video into RAM) and saves pose.json for instant calibration or release re-runs.")
    s5.add_video(80, 134, 1120, 540, VID_DIR / "02_pipeline_flow.mp4", "vid2_pipeline.mp4", poster_tmp, anim_delay=140)
    slides.append(s5)

    # 6. Working Method 1
    s6 = SlideBuilder(6, "Method 1: Vision & Slow-Mo", notes="Detail YOLO11 + ByteTrack stitching, torso-colour swap splitting, logistic regression selector (88.2%), RTMPose Halpe-26, SavGol smoothing, MotionBERT 3D, and 1700 deg/s slow-mo detection.")
    s6.add_header("06 · Working Method 1 — Vision Front End", "Tracking, Bowler Selection, Pose Cleaning & Slow-Motion", "Built to survive real match footage: crossing umpires, partial occlusions, zoomed cameras, and phone slow-mo.")
    s6.add_card(48, 136, 578, 260, "1. Tracking & Colour-Split Bowler Selector", [
        "YOLO11 + ByteTrack stitches broken tracks within 1.0 s and 0.5× box height.",
        "Torso HSV colour histograms (0.5 s window) split ID swaps when bowler passes batter/umpire.",
        "Logistic regression selector (bowler_selector.json) on 15 features hits 88.2% vs 71.8% rule.",
    ], top_color=ACCENT, badge="88.2% REAL", anim_delay=120)
    s6.add_card(654, 136, 578, 260, "2. Cropped Pose & Gap-Aware Smoothing", [
        "20%-padded bowler crop → RTMPose-m/x Halpe-26 (or MediaPipe) → 21 keypoints incl. heels/toes.",
        "Drops conf < 0.3, linearly fills gaps ≤ 5 frames, then Savitzky–Golay (window ≈ fps/10).",
        "Optional MotionBERT-Lite ONNX (243-frame window) lifts 2D poses to 3D depth z.",
    ], top_color=CYAN, badge="HALPE-26", anim_delay=240)
    s6.add_card(48, 416, 578, 250, "3. Slow-Motion Auto-Detection (slowmo.py)", [
        "Detects 2×–20× slow-mo from peak arm angular velocity (~1,700°/s expected in pace).",
        "Independent of camera pan; re-times clip to true real-time fps before phase/legality checks.",
    ], top_color=GOLD, badge="2× – 20×", anim_delay=360)
    s6.add_card(654, 416, 578, 250, "4. Camera-Distance Normalization (body.py)", [
        "Estimates standing height from vertical ankle-to-nose distance in run-up (top 20% × 1.15).",
        "Expresses stride, release height, and head offset as % of height across any zoom level.",
    ], top_color=GOOD, badge="% HEIGHT", anim_delay=480)
    slides.append(s6)

    # 7. Working Method 2 + Keyframe Strip
    s7 = SlideBuilder(7, "Method 2: Phases & Synth Lab", notes="Walk through the 7 phases, quadratic change-point foot contact fitting, BiLSTM release fusion (86.9% within 1 frame), and the 5 real phase keyframes below.")
    s7.add_header("07 · Working Method 2 — Temporal Event Detection", "Hybrid Phase Detection & Synthetic Skeleton Lab", "Detects 7 ordered events: run_up_start → bound → bfc → ffc → arm_horizontal → release → follow_through_end.")
    s7.add_card(48, 136, 578, 255, "Kinematic Change-Point Rules (heuristic.py)", [
        "BFC & FFC: 2-piece quadratic-to-flat least-squares fit on unsmoothed ankle track (0.1-fr steps).",
        "Arm horizontal: last upward 0° crossing of upper arm before release.",
        "Run-up & follow-through: sustained 0.1 s hip-speed threshold crossings.",
    ], top_color=CYAN, anim_delay=120)
    s7.add_card(654, 136, 578, 255, "BiLSTM Fusion & 3D Synthetic Ground Truth", [
        "2-layer BiLSTM (phase_model.pt) fused with rules when within 0.15 s → 86.9% within ±1 frame.",
        "synth/skeleton_gen.py: 3D anthropometric stick figure with 2-link leg IK & PCHIP splines.",
        "Supplies exact ground truth for legality, alignment, 10 faults, and left/right arm tests.",
    ], top_color=ACCENT, badge="86.9% ±1 FR", anim_delay=240)
    s7.add_rect(48, 412, 1184, 256, fill=SURFACE, border=BORDER, rounded=True, anim_delay=340)
    s7.add_textbox(66, 422, 1140, 28, [Paragraph("Real Auto-Extracted Keyframe Strip (Session 106284e0 · Side-On)", size_pt=13, color=GOLD, bold=True)], anim_delay=360)
    kfs = [
        ("kf_03_bfc.png", "03 · BFC"),
        ("kf_04_ffc.png", "04 · FFC"),
        ("kf_05_arm_horizontal.png", "05 · ARM HORIZ"),
        ("kf_06_release.png", "06 · RELEASE"),
        ("kf_07_follow_through_end.png", "07 · FOLLOW-THRU"),
    ]
    for i, (fn, lbl) in enumerate(kfs):
        kx = 66 + i * 232
        s7.add_image(kx, 458, 218, 152, IMG_DIR / fn, fn, anim_delay=400 + i * 70)
        s7.add_textbox(kx, 616, 218, 30, [Paragraph(lbl, size_pt=11, color=TEXT, bold=True, font="Consolas", align="ctr")], anim_delay=400 + i * 70)
    slides.append(s7)

    # 8. Working Method 3 + Real Angle Chart
    s8 = SlideBuilder(8, "Method 3: Legality & Faults", notes="Explain Modules A-C and show the real generated matplotlib angle chart with the 15-degree legality band and phase markers.")
    s8.add_header("08 · Working Method 3 — Modules A, B & C", "Elbow Legality, Alignment & 10 Biomechanical Faults", "Every metric knows which camera view it requires and explicitly flags unmeasurable checks instead of guessing.")
    s8.add_card(48, 136, 610, 258, "A. Elbow Legality & Front-Foot No-Ball", [
        "Extension = max([AH, release]) − min([AH, t_max]) via cubic fit on unsmoothed angles.",
        "Filters foreshortened frames (arm < 75% normal length) → LEGAL / NOT LEGAL / CAN'T JUDGE.",
        "HSV white-crease detector screens front-foot no-ball automatically at FFC.",
    ], top_color=ACCENT, badge="15° SCREEN", anim_delay=120)
    s8.add_card(48, 412, 610, 256, "B & C. Alignment & 10 Faults (33 Biomech Metrics)", [
        "Front/behind yaw = arcsin(signed_width / full_width) → side-on, semi-open, front-on, mixed.",
        "10 faults: knee collapse, over/understride, head fall, lateral flexion, weak front arm, run-up decel, low release, kinetic chain order, short follow-through.",
        "Weighted fault severity produces technique_score (/100).",
    ], top_color=CYAN, badge="VIEW-GATED", anim_delay=260)
    s8.add_rect(680, 136, 552, 532, fill=DARK_PLATE, border=BORDER, rounded=True, anim_delay=200)
    s8.add_image(694, 154, 524, 456, IMG_DIR / "delivery_01_angles.png", "delivery_01_angles.png", anim_delay=240)
    s8.add_textbox(694, 622, 524, 34, [Paragraph("Real Session Angle Curves (Elbow vs 15° Band · Front Knee · Trunk)", size_pt=11, color=MUTED, font="Consolas", align="ctr")], anim_delay=280)
    slides.append(s8)

    # 9. Working Method 4 + Ball Kalman Video
    s9 = SlideBuilder(9, "Method 4: Injury, Ball & DTW", notes="Let the Kalman ball tracker + pitch homography video play while explaining injury weights, ACWR workload, DTW similarity, and BiGRU pace/spin.")
    s9.add_header("09 · Working Method 4 — Modules D, E, F & G", "Injury Load, ACWR, Kalman Ball Tracking & DTW", "Combines explainable biomechanical risk weights with Kalman-filtered ball flight and DTW reference matching.")
    s9.add_card(48, 136, 470, 255, "D & E. Injury Screening & Workload", [
        "Weighted rules: Lumbar 0.40, Knee 0.20, Shoulder 0.15, Side Strain 0.15, Fatigue 0.10.",
        "Fatigue drifts vs balls 1–6 baseline; rolling ACWR (7d/28d) flags >1.5 + ECB spell caps.",
    ], top_color=GOLD, badge="EXPLAINABLE", anim_delay=120, bullet_size=12.0)
    s9.add_card(48, 410, 470, 258, "F & G. Kalman Ball, DTW & BiGRU", [
        "YOLO sports ball (conf 0.1) + gravity Kalman filter bridges ≤4 missed detections.",
        "4-point crease homography resolves airborne speed (1.85% synth err) & bounce zone.",
        "tslearn DTW (50 pts) vs synthetic references + attention BiGRU pace/spin.",
    ], top_color=CYAN, badge="KALMAN + DTW", anim_delay=260, bullet_size=12.0)
    s9.add_video(538, 136, 694, 532, VID_DIR / "04_ball_kalman_pitch.mp4", "vid4_ball.mp4", poster_tmp, anim_delay=180)
    slides.append(s9)

    # 10. Working Method 5 + Image Mode
    s10 = SlideBuilder(10, "Method 5: Coach, PDF & Image", notes="Explain local Ollama coaching (metrics JSON only), ReportLab PDF with live annotation appendix, and single-photo Image Mode.")
    s10.add_header("10 · Working Method 5 — Modules H, I & J", "Local Ollama AI Coach, ReportLab PDF & Image Mode", "Turns complex biomechanics numbers into plain-language coaching, drill plans, and printable PDF reports.")
    s10.add_card(48, 136, 650, 255, "H. Privacy-Safe Local LLM Coach (coach/llm.py)", [
        "Sends ONLY compact JSON metrics (top 3 weighted faults, legality, injury drivers) to localhost:11434.",
        "Supports llama3.1:8b & qwen2.5:3b, maps faults to drills.py, and powers Coach Chat.",
        "Automatic deterministic template fallback if Ollama is unavailable.",
    ], top_color=GOOD, badge="OLLAMA / TEMPLATE", anim_delay=120)
    s10.add_card(48, 410, 650, 258, "I & J. ReportLab PDF Appendix & Image Mode", [
        "PDF merges summary scores, keyframes, charts, disclaimers, and user-drawn canvas annotations.",
        "Image Mode (POST /analyze/image) screens single JPG/PNG posture (knee brace, trunk, arm slot).",
        "Raw uploaded image is deleted immediately after saving the annotated copy.",
    ], top_color=GOLD, badge="PDF + PHOTO", anim_delay=260)
    s10.add_rect(720, 136, 512, 532, fill=DARK_PLATE, border=BORDER, rounded=True, anim_delay=200)
    s10.add_image(736, 152, 480, 460, IMG_DIR / "image_mode_annotated.png", "image_mode_annotated.png", anim_delay=240)
    s10.add_textbox(736, 622, 480, 34, [Paragraph("Real Image Mode Output (annotated.png)", size_pt=11, color=MUTED, font="Consolas", align="ctr")], anim_delay=280)
    slides.append(s10)

    # 11. Live Video Demo Showcase (2 real videos side-by-side)
    s11 = SlideBuilder(11, "Video Demo: Real Outputs", notes="Play both real generated videos side by side: left shows full real match overlay with 33.6 deg flag; right shows 8x slow-motion cropped release reel.")
    s11.add_header("11 · Live Pipeline Video Showcase", "Real Match Footage Overlay & 8× Slow-Motion Release Reel", "Actual H.264 faststart videos produced by BowlSense (also inspectable frame-by-frame in the web Analysis Studio).")
    s11.add_video(48, 138, 580, 470, VID_DIR / "03_real_overlay_showcase.mp4", "vid3_real.mp4", poster_tmp, anim_delay=140)
    s11.add_textbox(48, 616, 580, 36, [Paragraph("Real Session 106284e0 · RTMPose + ByteTrack · Flagged 33.6° (>15°)", size_pt=12, color=ACCENT, bold=True, font="Consolas", align="ctr")], anim_delay=200)
    s11.add_video(652, 138, 580, 470, VID_DIR / "05_release_slowmo_reel.mp4", "vid5_reel.mp4", poster_tmp, anim_delay=220)
    s11.add_textbox(652, 616, 580, 36, [Paragraph("Real 8× Slow-Mo Release Crop · Wrist Trail & Release Freeze", size_pt=12, color=GOLD, bold=True, font="Consolas", align="ctr")], anim_delay=280)
    slides.append(s11)

    # 12. Quantitative Evaluation
    s12 = SlideBuilder(12, "Quantitative Evaluation", notes="Compare trained models vs rule baselines on held-out real videos (n=84..278) and synthetic ground truth. Explicitly note pace/spin is 63.1% and indicative.")
    s12.add_header("12 · Model Evaluation (Real Held-Out & Synthetic Truth)", "Trained Models vs. Rule Baselines", "Evaluated on 40 club-cricket videos (279 deliveries, video-level split) & synthetic ground truth via scripts/evaluate.py.")
    s12.add_rect(48, 136, 700, 532, fill=SURFACE, border=BORDER, rounded=True, anim_delay=100)
    s12.add_textbox(68, 148, 660, 30, [Paragraph("Accuracy vs. Baseline (Real & Synthetic Benchmarks)", size_pt=15, color=TEXT, bold=True)], anim_delay=120)

    bars = [
        ("Release ±1 frame (Hybrid BiLSTM + Rules, real)", 86.9, "86.9%  (Rules 61.9%)", ACCENT),
        ("Bowling Arm (Elbow at learned release, real n=84)", 94.0, "94.0%  (Wrist rule 61.9%)", GOOD),
        ("Camera View Classification (real n=278)", 93.2, "93.2%", CYAN),
        ("Bowler Selection (Logistic Selector, real n=85)", 88.2, "88.2%  (Rule 71.8%)", GOLD),
        ("Elbow Legality / 10 Faults Pooled (synthetic)", 93.8, "93.8% / 93.6%", GOOD),
        ("Pace vs Spin BiGRU (real n=84, indicative)", 63.1, "63.1%  (Majority 53.6%)", AMBER),
    ]
    by = 192
    for i, (label, val, txt, col) in enumerate(bars):
        dly = 160 + i * 70
        t1 = s12.add_textbox(68, by, 440, 24, [Paragraph(label, size_pt=11.5, color=TEXT, bold=True)])
        t2 = s12.add_textbox(510, by, 218, 24, [Paragraph(txt, size_pt=11, color=col, bold=True, font="Consolas", align="r")])
        bg_bar = s12.add_rect(68, by + 26, 660, 14, fill=DARK_PLATE, border=BORDER, rounded=True, radius_adj=50000)
        fg_bar = s12.add_rect(68, by + 26, max(12, 660 * (val / 100.0)), 14, fill=col, border=None, rounded=True, radius_adj=50000)
        s12.anim_groups.append((dly, [t1, t2, bg_bar, fg_bar]))
        by += 68

    s12.add_textbox(68, 612, 660, 36, [Paragraph("Synthetic MAE:  Elbow Extension 1.95°  ·  Counter-Rotation 1.73°  ·  Ball Speed 1.85%", size_pt=11.5, color=MUTED, font="Consolas")], anim_delay=620)
    s12.add_rect(770, 136, 462, 256, fill=DARK_PLATE, border=BORDER, rounded=True, anim_delay=200)
    s12.add_image(782, 144, 438, 240, IMG_DIR / "eval_cm_arm_learned.png", "eval_cm_arm_learned.png", anim_delay=240)
    s12.add_rect(770, 412, 462, 256, fill=DARK_PLATE, border=BORDER, rounded=True, anim_delay=300)
    s12.add_image(782, 420, 438, 240, IMG_DIR / "eval_cm_faults_pooled.png", "eval_cm_faults_pooled.png", anim_delay=340)
    slides.append(s12)

    # 13. Engineering Rigor
    s13 = SlideBuilder(13, "Engineering & Testing", notes="Highlight the 16-phase build, check.py gates, BOWLSENSE_OFFLINE=1 integration suite, 2-process WAL concurrency test, and schema-generated TS types.")
    s13.add_header("13 · Engineering Rigor & Verification", "Full-Stack Quality Gates (scripts/check.py)", "Built across 16 gated phases with strict static typing, offline socket tests, concurrent DB tests, and browser E2E.")
    s13.add_card(48, 138, 610, 526, "Automated Verification Suite", [
        "check_urls.py — enforces zero external URLs across Python, TS, and YAML runtime files.",
        "ruff + black + mypy --strict across ml/, run.py, and scripts/.",
        "test_offline_suite.py — runs full synthetic pipeline + FastAPI + Worker under BOWLSENSE_OFFLINE=1.",
        "test_processes.py — real Uvicorn API + Worker OS processes write concurrently to one SQLite WAL DB with zero lock errors.",
        "Web CI: ESLint, Prettier, next build, Vitest, and Playwright (Microsoft Edge) full-stack upload-to-results smoke test.",
    ], top_color=GOOD, badge="16 PHASES DONE", anim_delay=120, bullet_size=13.0)
    s13.add_card(682, 138, 550, 250, "Single-Source Type Contracts", [
        "Every cross-module structure is a strict Pydantic v2 model in schemas.py.",
        "npm run gen-types exports JSON Schema → generates web/lib/types.ts automatically so frontend & API never drift.",
    ], top_color=CYAN, badge="GEN-TYPES", anim_delay=260, bullet_size=12.8)
    s13.add_card(682, 414, 550, 250, "Human-in-the-Loop Studio Overrides", [
        "Pick the Bowler: click the right person from people.json and re-run without re-uploading.",
        "Set Release Here: POST /deliveries/{id}/release recomputes legality & keyframes from saved pose.json in seconds.",
        "4-Point Calibration: click crease corners once to unlock speed, length & line.",
    ], top_color=GOLD, badge="STUDIO CONTROLS", anim_delay=380, bullet_size=12.5)
    slides.append(s13)

    # 14. Limitations & Future Work
    s14 = SlideBuilder(14, "Limitations & Roadmap", notes="End with scientific honesty: ICC 3D and medical disclaimers, why BowlSense refuses to guess (CAN'T JUDGE / None), dataset gaps, and future roadmap.")
    s14.add_header("14 · Limitations, Disclaimers & Future Work", "Scientific Honesty & Next Steps", "Designed around transparent uncertainty: BowlSense withholds metrics when camera angle, fps, or calibration cannot support them.")
    s14.add_card(48, 138, 578, 420, "Mandatory Disclaimers & Known Limits", [
        "Legality: 2D video screening only — official ICC testing requires 3D optical motion capture.",
        "Injury Risk: transparent rule-based heuristic, NOT a trained medical model or medical advice.",
        "Refusal over guessing: returns CAN'T JUDGE or None when uncalibrated, <60 fps, or wrong view.",
        "Dataset gaps: pace/spin (63.1%) & left-armers (3 bowlers) are modest; real ball tracking lacks labelled ground truth.",
    ], top_color=ACCENT, badge="HONEST LIMITS", anim_delay=140, bullet_size=12.8)
    s14.add_card(654, 138, 578, 420, "Future Roadmap", [
        "Dual-Camera Sync: pair side-on + front-on clips simultaneously for complete 3D alignment + legality.",
        "3D MoCap Benchmark: validate MotionBERT-Lite 3D elbow angles against optical motion capture.",
        "Auto Crease & High-FPS Dataset: expand left-arm & 120–240 fps clips plus automatic Hough crease detection.",
        "On-Device Bowler ID: activate GRU bowler recognition once ≥3 bowlers reach ≥20 stored deliveries.",
    ], top_color=CYAN, badge="ROADMAP", anim_delay=280, bullet_size=12.8)
    f_r = s14.add_rect(48, 580, 1184, 84, fill=SURFACE2, border=GOLD, rounded=True, anim_delay=420)
    f_t = s14.add_textbox(68, 592, 1144, 62, [
        Paragraph("Thank You — Questions & Live Demo", size_pt=18, color=GOLD, bold=True, font="Georgia", space_after_pt=4),
        Paragraph("Run locally anytime:   python run.py   →   http://127.0.0.1:3000   (100% offline-capable)", size_pt=12.5, color=TEXT, font="Consolas"),
    ], anim_delay=440)
    slides.append(s14)

    return slides


def write_pptx(slides: list[SlideBuilder], out_path: Path) -> None:
    tmp_dir = ROOT / "presentation" / ".tmp_posters"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Re-build slides passing tmp_dir so video posters are extracted cleanly
    # (Already passed during build_slides; let's call build_slides directly here)
    pass


def main() -> None:
    tmp_dir = ROOT / "presentation" / ".tmp_posters"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    slides = build_slides(tmp_dir)
    n = len(slides)
    assert n <= 14, f"Too many slides: {n}"

    # Read reusable boilerplate from existing template pptx
    keep_prefixes = (
        "docProps/",
        "ppt/slideMasters/",
        "ppt/slideLayouts/",
        "ppt/notesMasters/",
        "ppt/theme/",
        "ppt/printerSettings/",
        "ppt/presProps.xml",
        "ppt/viewProps.xml",
        "ppt/tableStyles.xml",
        "_rels/.rels",
    )

    with zipfile.ZipFile(TEMPLATE_PPTX, "r") as zin, zipfile.ZipFile(OUT_PPTX, "w", zipfile.ZIP_DEFLATED) as zout:
        copied_entries: set[str] = set()
        for item in zin.infolist():
            if item.filename.startswith(keep_prefixes):
                zout.writestr(item.filename, zin.read(item.filename))
                copied_entries.add(item.filename)

        # Write slides, slide rels, notes, notes rels, and deduplicated media
        written_media: set[str] = set()
        for s in slides:
            zout.writestr(f"ppt/slides/slide{s.idx}.xml", s.build_slide_xml())
            zout.writestr(f"ppt/slides/_rels/slide{s.idx}.xml.rels", s.build_rels_xml())
            zout.writestr(f"ppt/notesSlides/notesSlide{s.idx}.xml", s.build_notes_xml())
            zout.writestr(f"ppt/notesSlides/_rels/notesSlide{s.idx}.xml.rels", s.build_notes_rels_xml())
            for arc_name, src_path in s.media_files:
                if arc_name not in written_media:
                    compress = zipfile.ZIP_STORED if arc_name.endswith(".mp4") else zipfile.ZIP_DEFLATED
                    zout.write(src_path, arc_name, compress_type=compress)
                    written_media.add(arc_name)

        # ppt/_rels/presentation.xml.rels
        pres_rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>',
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/printerSettings" Target="printerSettings/printerSettings1.bin"/>',
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
            '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
            '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
            '<Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
            '<Relationship Id="rId7" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="notesMasters/notesMaster1.xml"/>',
        ]
        sld_ids = []
        for i in range(1, n + 1):
            rid = f"rId{7 + i}"
            pres_rels.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            )
            sld_ids.append(f'<p:sldId id="{255 + i}" r:id="{rid}"/>')

        zout.writestr(
            "ppt/_rels/presentation.xml.rels",
            (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'{"".join(pres_rels)}</Relationships>'
            ).encode("utf-8"),
        )

        # ppt/presentation.xml
        zout.writestr(
            "ppt/presentation.xml",
            (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1" autoCompressPictures="0">'
                '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
                '<p:notesMasterIdLst><p:notesMasterId r:id="rId7"/></p:notesMasterIdLst>'
                f'<p:sldIdLst>{"".join(sld_ids)}</p:sldIdLst>'
                '<p:sldSz cx="12192000" cy="6858000" type="screen16x9"/>'
                '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
            ).encode("utf-8"),
        )

        # [Content_Types].xml
        overrides = [
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-officedocument.core-properties+xml"/>',
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
            '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>',
        ]
        for entry in sorted(copied_entries):
            if entry.startswith("ppt/slideLayouts/") and entry.endswith(".xml"):
                overrides.append(
                    f'<Override PartName="/{entry}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
                )
        for i in range(1, n + 1):
            overrides.append(
                f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
            overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )

        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="bin" ContentType="application/vnd.openxmlformats-officedocument.presentationml.printerSettings"/>'
            '<Default Extension="jpeg" ContentType="image/jpeg"/>'
            '<Default Extension="mp4" ContentType="video/mp4"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'{"".join(overrides)}</Types>'
        )
        zout.writestr("[Content_Types].xml", ct_xml.encode("utf-8"))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Built {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB, {n} slides)")


if __name__ == "__main__":
    main()

package transit;
import java.io.*;
import java.net.URI;
import java.net.http.*;
import java.nio.file.*;
import java.sql.*;
import java.util.*;
import java.util.concurrent.*;

import org.postgresql.PGConnection;
import org.springframework.boot.*;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import jakarta.servlet.http.HttpServletRequest;

@RestController
@SpringBootApplication
public class Demo {
    private final ExecutorService queue = Executors.newSingleThreadExecutor();
    private final BCryptPasswordEncoder encoder = new BCryptPasswordEncoder(12);
    private final Map<String,String> credentials = Map.of(
        "analyst", encoder.encode(System.getenv("DEMO_ANALYST")),
        "admin", encoder.encode(System.getenv("DEMO_ADMIN")));
    private boolean analystEnabled() {
        try (var c=db(); var s=c.createStatement(); var rows=s.executeQuery("select enabled from staff where name='analyst'")) {
            return rows.next() && rows.getBoolean(1);
        } catch(SQLException error) {
            throw deny(HttpStatus.SERVICE_UNAVAILABLE);
        }
    }

    static Connection db() throws SQLException {
        return DriverManager.getConnection("jdbc:postgresql://127.0.0.1:18564/postgres",
            System.getProperty("user.name"), "");
    }

    public static void main(String[] args) throws Exception {
        try (var c = db(); var s = c.createStatement()) {
            s.execute("create table if not exists staff(name text primary key,enabled boolean)");
            s.execute("insert into staff values('analyst',true) on conflict do nothing");
            s.execute("create table if not exists runs(id uuid primary key, owner_name text, token uuid, mode text, fleet text, lanes int, status text, grams double precision, km double precision, segments int, unique(owner_name,token))");
            s.execute("create table if not exists segments(id uuid, trip text, seq int, km double precision, g double precision, primary key(id,trip,seq))");
            s.execute("update runs set status='interrupted' where status in ('running','queued')");
        }
        SpringApplication.run(Demo.class,args);
    }

    static ResponseStatusException deny(HttpStatus status) {
        return new ResponseStatusException(status);
    }

    String account(HttpServletRequest req) {
        var session = req.getSession(false);
        if(session==null) throw deny(HttpStatus.UNAUTHORIZED);
        String user = (String) session.getAttribute("account");
        if (user==null || ("analyst".equals(user) && !analystEnabled())) throw deny(HttpStatus.FORBIDDEN);
        return user;
    }

    record Login(String user, String password) {}
    @PostMapping("/api/login")
    public void login(@RequestBody Login login,HttpServletRequest req) {
        String hash = credentials.get(login.user());
        if(hash==null || !encoder.matches(login.password(),hash) ||
           ("analyst".equals(login.user()) && !analystEnabled())) throw deny(HttpStatus.UNAUTHORIZED);
        if(req.getSession(false)!=null) req.getSession().invalidate();
        var fresh = req.getSession(true);
        fresh.setAttribute("account",login.user());
    }

    @PostMapping(value="/api/disable",consumes="application/json")
    public void disable(HttpServletRequest req) {
        if(!"admin".equals(account(req))) throw deny(HttpStatus.FORBIDDEN);
        try (var c=db(); var s=c.createStatement()) {
            s.executeUpdate("update staff set enabled=false where name='analyst'");
        } catch(SQLException error) {
            throw deny(HttpStatus.SERVICE_UNAVAILABLE);
        }
    }

    record Request(UUID key, String mode, String fleet, int lanes) {}
    @PostMapping("/api/analyses")
    @ResponseStatus(HttpStatus.ACCEPTED)
    public Map<String,UUID> submit(HttpServletRequest req,@RequestBody Request spec) throws Exception {
        String owner = account(req);
        if(spec.key()==null || !Set.of("model","schedule","day").contains(spec.mode()) ||
            !Set.of("A","B").contains(spec.fleet()) || spec.lanes()<1 || spec.lanes()>2 ||
            (spec.lanes()==2 && !spec.mode().equals("day"))) throw deny(HttpStatus.BAD_REQUEST);
        UUID id=UUID.randomUUID();
        try(var conn=db();var q=conn.prepareStatement("""
            insert into runs(id,owner_name,token,mode,fleet,lanes,status)
            values(?,?,?,?,?,?,'queued')
            on conflict(owner_name,token) do update set token=excluded.token
            where runs.mode=excluded.mode and runs.fleet=excluded.fleet and runs.lanes=excluded.lanes
            returning id""")) {
            q.setObject(1,id);
            q.setString(2,owner);
            q.setObject(3,spec.key());
            q.setString(4,spec.mode());
            q.setString(5,spec.fleet());
            q.setInt(6,spec.lanes());
            var rows=q.executeQuery();
            if(!rows.next()) throw deny(HttpStatus.CONFLICT);
            UUID saved=rows.getObject(1,UUID.class);
            if(saved.equals(id)) queue.submit(()->compute(id,spec));
            return Map.of("id",saved);
        }
    }

    @GetMapping("/api/jobs/{id}")
    public Map<String,Object> read(@PathVariable("id") UUID id,HttpServletRequest req) throws SQLException {
        account(req);
        try(var conn=db();var q=conn.prepareStatement("select * from runs where id=?")) {
            q.setObject(1,id);
            var rows=q.executeQuery();
            if(!rows.next()) throw deny(HttpStatus.NOT_FOUND);
            var result=new HashMap<String,Object>();
            for(String key:List.of("id","mode","fleet","status","grams","km","segments"))
                result.put(key,rows.getObject(key));
            return result;
        }
    }

    void requestTimes(UUID id,Path dir) throws Exception {
        var http=HttpRequest.newBuilder(URI.create("http://127.0.0.1:18566/"+id))
            .timeout(java.time.Duration.ofSeconds(25)).POST(HttpRequest.BodyPublishers.noBody()).build();
        var response=HttpClient.newHttpClient().send(http,HttpResponse.BodyHandlers.ofString());
        if(response.statusCode()!=200 || !id.toString().equals(response.body())) throw new IOException("Job mismatch");
        List<String> lines=Files.readAllLines(dir.resolve("times.csv"));
        if(lines.size()!=49 || !lines.getFirst().equals("trip,seq,endseq,scheduled,seconds"))
            throw new IOException("Invalid interval schema");
        Set<String> keys=new HashSet<>();
        for(String line:lines.subList(1,lines.size())){
            String[] fields=line.split(",");
            double seconds=Double.parseDouble(fields[4]);
            if(fields.length!=5 || !keys.add(fields[0]+"/"+fields[1]) ||
               !Double.isFinite(seconds) || seconds<=0 || Integer.parseInt(fields[3])<=0)
                throw new IOException("Invalid travel time");
        }
    }

    void compute(UUID id, Request spec) {
        List<Process> workers=new ArrayList<>();
        try {
            state(id,"running");
            Path dir=Files.createDirectory(Path.of("jobs",id.toString()));
            if(spec.mode().equals("model")) requestTimes(id,dir);
            Files.write(dir.resolve("pending"),List.of(spec.mode(),spec.fleet(),String.valueOf(spec.lanes())));
            Files.move(dir.resolve("pending"),dir.resolve("ready"),StandardCopyOption.ATOMIC_MOVE);
            for(int i=1;i<=spec.lanes();i++) {
                var command=new ProcessBuilder("R","--vanilla","-s","-f","worker.R","--args",dir.toString(),String.valueOf(i));
                command.environment().keySet().removeIf(key->key.startsWith("DEMO_"));
                workers.add(command.redirectErrorStream(true).redirectOutput(dir.resolve("worker"+i+".log").toFile()).start());
            }
            for(Process process: workers)
                if(!process.waitFor(300,TimeUnit.SECONDS) || process.exitValue()!=0) throw new IOException("R failed");
            publish(dir,id,spec);
        } catch(Exception e) {
            e.printStackTrace();
            try {state(id,"failed");} catch(SQLException dbError){dbError.printStackTrace();}
        } finally {
            for(Process process:workers) if(process.isAlive()) process.destroyForcibly();
        }
    }

    void state(UUID id,String status) throws SQLException {
        try(var c=db();var q=c.prepareStatement("update runs set status=? where id=?")){
            q.setString(1,status);
            q.setObject(2,id);
            q.executeUpdate();
        }
    }

    void publish(Path dir,UUID id,Request spec) throws Exception {
        try(var c=db();var s=c.createStatement()) {
            c.setAutoCommit(false);
            s.execute("create temporary table batch(trip text,seq int,km double precision,g double precision) on commit drop");
            for(int i=1;i<=spec.lanes();i++)
                try(var in=Files.newInputStream(dir.resolve("lane"+i))) {
                    c.unwrap(PGConnection.class).getCopyAPI().copyIn("copy batch from stdin csv header",in);
                }
            var r=s.executeQuery("select count(distinct trip),count(*),sum(km),sum(g) from batch");
            r.next();
            int count=r.getInt(2);
            double km=r.getDouble(3), grams=r.getDouble(4);
            boolean day=spec.mode().equals("day");
            if(r.getInt(1)!=(day?14693:6) || count!=(day?380243:138) ||
               !Double.isFinite(km+grams) || km<=0 || grams<=0) throw new IOException("Coverage or mass mismatch");
            try(var insert=c.prepareStatement("insert into segments select ?,* from batch");
                var update=c.prepareStatement("update runs set status='succeeded',grams=?,km=?,segments=? where id=? and status='running'")){
                insert.setObject(1,id);
                insert.executeUpdate();
                update.setDouble(1,grams);
                update.setDouble(2,km);
                update.setInt(3,count);
                update.setObject(4,id);
                if(update.executeUpdate()!=1) throw new IOException("State changed");
            }
            c.commit();
        }
    }
}

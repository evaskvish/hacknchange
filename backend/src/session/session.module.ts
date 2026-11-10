import { Module } from '@nestjs/common';
import { SessionService } from './session.service.js';
import { PrismaModule } from '../prisma/prisma.module.js';

@Module({
  providers: [SessionService],
  imports: [PrismaModule]
})
export class SessionModule {}
